// SPDX-License-Identifier: Apache-2.0
// Opt-in block-sparse DSA prefill indexer for NemoChonk (gfx1151).
// Dense launchers stay untouched. Sparse kernels skip unselected 64-token KV
// pages: no index-key load and no QK WMMA for those pages.
#pragma once

#include "dsa.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace crucible::nemochonk {

struct SparsePrefillConfig {
  int min_ctx = 0;          // 0 disables. Sparse starts once kv_len >= min_ctx.
  float keep_ratio = 0.25f; // Fraction of middle KV blocks kept per query block.
  int sink_blocks = 4;      // Always keep the first N 64-token KV blocks.
  int local_blocks = 16;    // Always keep the most recent M KV blocks.
};

inline SparsePrefillConfig& SparsePrefill() {
  static SparsePrefillConfig cfg;
  return cfg;
}

inline bool SparsePrefillActive(int kv_len, bool draft, bool exact, bool prefill) {
  const auto& cfg = SparsePrefill();
  return cfg.min_ctx > 0 && prefill && !draft && !exact && kv_len >= cfg.min_ctx;
}

inline int SparsePrefillKeepCount(int middle, float keep_ratio) {
  if (middle <= 0) return 0;
  const float ratio = std::clamp(keep_ratio, 0.0f, 1.0f);
  const int keep = int(std::ceil(double(middle) * double(ratio)));
  return std::clamp(keep, 1, middle);
}

}  // namespace crucible::nemochonk

namespace crucible::nemochonk::kernels::sparse_prefill {

inline constexpr int kBlockTokens = 64;
inline constexpr int kMaxKvBlocks = (kDsaContext + kBlockTokens - 1) / kBlockTokens;
inline constexpr int kMaxQueryBlocks = 32;
inline constexpr int kIndexDim = 128;
inline constexpr int kIndexHeads = 4;

struct Workspace {
  float* kv_centroid = nullptr;
  float* kv_radius = nullptr;
  float* q_centroid = nullptr;
  float* q_weight = nullptr;
  float* block_score = nullptr;
  int* active_ids = nullptr;
  int* active_count = nullptr;
  int max_keep = 0;
  bool ready = false;
};

inline Workspace& Ws() {
  static Workspace w;
  return w;
}

inline bool& PassActive() {
  static thread_local bool active = false;
  return active;
}

inline void BeginPass(int kv_len, bool draft, bool exact, bool prefill) {
  PassActive() = SparsePrefillActive(kv_len, draft, exact, prefill);
}

inline void EndPass() { PassActive() = false; }

inline bool Active(int kv_len) {
  return PassActive() && SparsePrefill().min_ctx > 0 && kv_len >= SparsePrefill().min_ctx;
}

#if defined(__HIPCC__) || defined(__HIP__)

namespace detail {

using dsa_detail::DsaU32x4;
using dsa_detail::F16x16;
using dsa_detail::F8;
using dsa_detail::inf;
using dsa_detail::resolve_seg_page_const;
using dsa_detail::tile_page;
using dsa_detail::unpack_e4m3_16;

__device__ __forceinline__ float decode_e4(uint8_t x) {
  const int sign = x >> 7, exp = (x >> 3) & 15, mant = x & 7;
  float mag;
  if (!exp) mag = float(mant) * 0x1p-9f;
  else mag = (1.0f + float(mant) * 0.125f) * exp2f(float(exp - 7));
  return sign ? -mag : mag;
}

__device__ __forceinline__ const DsaIndexPage* page_at(const DsaIndexPage* pages, DsaBatch batch, int logical_page) {
  if (!batch.page_ids) return pages + logical_page;
  const int phys = batch.page_ids[logical_page];
  return resolve_seg_page_const(pages, batch.idx_segs, phys);
}

static __global__ void __launch_bounds__(128)
    SummarizeKv(const DsaIndexPage* __restrict__ pages, DsaBatch batch, int n_blocks,
                float* __restrict__ centroid, float* __restrict__ radius) {
  const int b = blockIdx.x;
  if (b >= n_blocks) return;
  const int t = threadIdx.x;
  const DsaIndexPage* pg = page_at(pages, batch, b);
  const int tokens = min(kBlockTokens, batch.context - b * kBlockTokens);
  __shared__ float sum[kIndexDim];
  __shared__ float mean[kIndexDim];
  if (t < kIndexDim) sum[t] = 0.0f;
  __syncthreads();
  if (t < kIndexDim) {
    float acc = 0.0f;
    for (int i = 0; i < tokens; ++i) acc += decode_e4(pg->k[i][t]) * pg->scale[i];
    sum[t] = acc;
  }
  __syncthreads();
  if (t < kIndexDim) mean[t] = tokens ? sum[t] / float(tokens) : 0.0f;
  __syncthreads();
  if (t < kIndexDim) centroid[size_t(b) * kIndexDim + t] = mean[t];
  float local_r = 0.0f;
  for (int i = t; i < tokens; i += 128) {
    float d2 = 0.0f, n2 = 0.0f;
    for (int d = 0; d < kIndexDim; ++d) {
      const float v = decode_e4(pg->k[i][d]) * pg->scale[i];
      const float delta = v - mean[d];
      d2 = fmaf(delta, delta, d2);
      n2 = fmaf(v, v, n2);
    }
    // RBS-style bound: keep the larger of centroid residual and raw norm so a
    // diluted mean cannot hide a sharp key.
    local_r = fmaxf(local_r, fmaxf(sqrtf(d2), sqrtf(n2)));
  }
  __shared__ float red[128];
  red[t] = local_r;
  __syncthreads();
  for (int stride = 64; stride; stride >>= 1) {
    if (t < stride) red[t] = fmaxf(red[t], red[t + stride]);
    __syncthreads();
  }
  if (!t) radius[b] = red[0];
}

static __global__ void __launch_bounds__(128)
    SummarizeQueries(const DsaIndexQuery* __restrict__ query, DsaBatch batch, int qb0, int n_qb,
                     float* __restrict__ q_centroid, float* __restrict__ q_weight) {
  const int local = blockIdx.x;
  if (local >= n_qb) return;
  const int qb = qb0 + local;
  const int t = threadIdx.x;
  const int q0 = qb * kBlockTokens;
  const int q1 = min(q0 + kBlockTokens, batch.first + batch.queries);
  const int begin = max(q0, batch.first);
  __shared__ float sum_q[kIndexHeads][kIndexDim];
  __shared__ float sum_w[kIndexHeads];
  __shared__ int count;
  if (t < kIndexDim) {
    for (int h = 0; h < kIndexHeads; ++h) sum_q[h][t] = 0.0f;
  }
  if (t < kIndexHeads) sum_w[t] = 0.0f;
  if (!t) count = 0;
  __syncthreads();
  for (int pos = begin; pos < q1; ++pos) {
    const int r = pos - batch.first;
    if (r < 0 || r >= batch.queries) continue;
    if (t < kIndexDim) {
      for (int h = 0; h < kIndexHeads; ++h)
        atomicAdd(&sum_q[h][t], decode_e4(query[r].q[h][t]));
    }
    if (t < kIndexHeads) atomicAdd(&sum_w[t], query[r].weight[t]);
    if (!t) atomicAdd(&count, 1);
  }
  __syncthreads();
  const float inv = count ? 1.0f / float(count) : 0.0f;
  if (t < kIndexDim) {
    for (int h = 0; h < kIndexHeads; ++h)
      q_centroid[(size_t(local) * kIndexHeads + h) * kIndexDim + t] = sum_q[h][t] * inv;
  }
  if (t < kIndexHeads) q_weight[local * kIndexHeads + t] = sum_w[t] * inv;
}

static __global__ void ScoreBlocks(const float* __restrict__ kv_centroid, const float* __restrict__ kv_radius,
                                   const float* __restrict__ q_centroid, const float* __restrict__ q_weight,
                                   DsaBatch batch, int qb0, int n_qb, int n_blocks, int sink, int local_keep,
                                   float* __restrict__ scores) {
  const int local = blockIdx.x;
  const int b = threadIdx.x + blockIdx.y * blockDim.x;
  if (local >= n_qb || b >= n_blocks) return;
  const int qb = qb0 + local;
  const int q_end = min((qb + 1) * kBlockTokens, batch.first + batch.queries);
  const int kv_end = min((b + 1) * kBlockTokens, batch.context);
  float* row = scores + size_t(local) * n_blocks;
  if (kv_end <= 0 || b * kBlockTokens >= q_end) {
    row[b] = -inf;
    return;
  }
  const int local_start = max(0, qb - local_keep + 1);
  if (b < sink || b >= local_start) {
    row[b] = inf;  // Mandatory sink / local window. Ranked above every middle score.
    return;
  }
  float score = 0.0f;
  float qn = 0.0f;
  for (int h = 0; h < kIndexHeads; ++h) {
    float dot = 0.0f, n2 = 0.0f;
    const float* qv = q_centroid + (size_t(local) * kIndexHeads + h) * kIndexDim;
    const float* kv = kv_centroid + size_t(b) * kIndexDim;
    for (int d = 0; d < kIndexDim; ++d) {
      dot = fmaf(qv[d], kv[d], dot);
      n2 = fmaf(qv[d], qv[d], n2);
    }
    const float qnorm = sqrtf(n2);
    qn = fmaxf(qn, qnorm);
    // Dual-band: centroid match plus an RBS radius margin.
    score += q_weight[local * kIndexHeads + h] * fmaxf(0.0f, dot + qnorm * kv_radius[b]);
  }
  row[b] = score + 1.0e-6f * qn;
}

static __global__ void SelectBlocks(const float* __restrict__ scores, DsaBatch batch, int qb0, int n_qb,
                                    int n_blocks, int sink, int local_keep, int keep_middle,
                                    int* __restrict__ active_ids, int* __restrict__ active_count, int max_keep) {
  const int local = blockIdx.x;
  if (local >= n_qb) return;
  const int qb = qb0 + local;
  const int q_end = min((qb + 1) * kBlockTokens, batch.first + batch.queries);
  const int visible_blocks = min(n_blocks, (q_end + kBlockTokens - 1) / kBlockTokens);
  const int local_start = max(0, qb - local_keep + 1);
  const int sink_end = min(sink, visible_blocks);
  const int mid_begin = sink_end;
  const int mid_end = min(local_start, visible_blocks);
  const int middle = max(0, mid_end - mid_begin);
  const int keep = middle <= 0 ? 0 : min(keep_middle, middle);
  const float* row = scores + size_t(local) * n_blocks;
  int* out = active_ids + size_t(local) * max_keep;
  int n = 0;
  auto push = [&](int b) {
    if (n < max_keep) out[n++] = b;
  };
  for (int b = 0; b < sink_end; ++b) push(b);
  // Iterative top-k over middle blocks. Ties keep the earlier block.
  for (int k = 0; k < keep; ++k) {
    int best = -1;
    float best_s = -inf;
    for (int b = mid_begin; b < mid_end; ++b) {
      bool taken = false;
      for (int i = sink_end; i < n; ++i)
        if (out[i] == b) {
          taken = true;
          break;
        }
      if (taken) continue;
      const float s = row[b];
      if (best < 0 || s > best_s || (s == best_s && b < best)) {
        best = b;
        best_s = s;
      }
    }
    if (best >= 0) push(best);
  }
  for (int b = max(local_start, sink_end); b < visible_blocks; ++b) push(b);
  // Compact into causal order.
  for (int i = 0; i < n; ++i)
    for (int j = i + 1; j < n; ++j)
      if (out[j] < out[i]) {
        const int tmp = out[i];
        out[i] = out[j];
        out[j] = tmp;
      }
  active_count[local] = n;
}

static __global__ void FillNegInf(float* scores, DsaBatch batch, int key_start, int key_end, int stride) {
  const int r = blockIdx.y;
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= batch.queries || col >= stride) return;
  scores[size_t(r) * stride + col] = -inf;
  (void)key_start;
  (void)key_end;
}

// Score only selected 64-token pages. Unselected pages never launch, so they
// issue zero index-key loads and zero QK WMMA. Kept tiles reuse the dense
// PanelIndexScoresF16 WMMA layout.
static __global__ void __launch_bounds__(256)
    ScoreSelectedPages(const DsaIndexQuery* __restrict__ query, const DsaIndexPage* __restrict__ pages,
                       float* __restrict__ scores, DsaBatch batch, int qb0, const int* __restrict__ active_ids,
                       const int* __restrict__ active_count, int max_keep, int key_start, int key_end,
                       int score_stride, bool window_local) {
  const int local = blockIdx.x;
  const int slot = blockIdx.y;
  if (slot >= active_count[local]) return;
  const int kv_block = active_ids[size_t(local) * max_keep + slot];
  const int page_start = kv_block * kBlockTokens;
  if (page_start >= key_end || page_start + kBlockTokens <= key_start) return;
  const int qb = qb0 + local;
  const DsaIndexPage* pg = page_at(pages, batch, kv_block);
  const int t = threadIdx.x;
  const int wave = t >> 5;
  const int lane = t & 15;
  const int tokens = min(kBlockTokens, batch.context - page_start);
  __shared__ F16x16 q_pack[4][8][16];
  __shared__ F16x16 k_pack[4][8][16];
  __shared__ float k_scale[64];

  if (t < 64) k_scale[t] = t < tokens ? pg->scale[t] : 0.0f;
  if (t < 128) {
    const int i = t >> 3, j = t & 7;
    for (int k_tile = 0; k_tile < 4; ++k_tile) {
      DsaU32x4 raw = {};
      const int key_i = k_tile * 16 + i;
      if (i < 16 && key_i < tokens) __builtin_memcpy(&raw, pg->k[key_i] + 16 * j, 16);
      k_pack[k_tile][j][i] = unpack_e4m3_16(raw);
    }
  }
  __syncthreads();

  const int k_tile = wave & 3;
  const int key0 = page_start + k_tile * 16;
  const bool tile_live = key0 < key_end && key0 + 16 > key_start;
  const int p = key0 + lane;

  for (int q_group = 0; q_group < 4; ++q_group) {
    if (t < 128) {
      const int i = t >> 3, j = t & 7;
      for (int panel = 0; panel < 4; ++panel) {
        const int q_local = q_group * 16 + panel * 4 + (i / 8) * 2 + (i & 1);
        const int h = (i / 2) & 3;
        const int pos = qb * kBlockTokens + q_local;
        const int r = pos - batch.first;
        DsaU32x4 raw = {};
        if (r >= 0 && r < batch.queries) __builtin_memcpy(&raw, query[r].q[h] + 16 * j, 16);
        q_pack[panel][j][i] = unpack_e4m3_16(raw);
      }
    }
    __syncthreads();
    F8 dot[4] = {};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const F16x16 k_frag = k_pack[k_tile][j][lane];
#pragma unroll
      for (int panel = 0; panel < 4; ++panel)
        dot[panel] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q_pack[panel][j][lane], k_frag, dot[panel]);
    }
    if (tile_live && p < key_end && p >= key_start && (p - page_start) < tokens) {
      const float page_scale = k_scale[p - page_start];
#pragma unroll
      for (int panel = 0; panel < 4; ++panel) {
#pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
          const int q_local = q_group * 16 + panel * 4 + pair * 2 + ((t >> 4) & 1);
          const int pos = qb * kBlockTokens + q_local;
          const int r = pos - batch.first;
          if (r < 0 || r >= batch.queries) continue;
          float score = 0.0f;
#pragma unroll
          for (int h = 0; h < 4; ++h) score += fmaxf(0.0f, dot[panel][pair * 4 + h]) * query[r].weight[h];
          score *= page_scale;
          const int col = window_local ? (p - key_start) : p;
          scores[size_t(r) * score_stride + col] = p < batch.visible(r) ? score : -inf;
        }
      }
    }
    __syncthreads();
  }
}

inline hipError_t EnsureWorkspace() {
  auto& w = Ws();
  if (w.ready) return hipSuccess;
  w.max_keep = kMaxKvBlocks;
  const size_t kv_c = size_t(kMaxKvBlocks) * kIndexDim * sizeof(float);
  const size_t q_c = size_t(kMaxQueryBlocks) * kIndexHeads * kIndexDim * sizeof(float);
  const size_t scores = size_t(kMaxQueryBlocks) * kMaxKvBlocks * sizeof(float);
  const size_t ids = size_t(kMaxQueryBlocks) * kMaxKvBlocks * sizeof(int);
  if (hipMalloc(&w.kv_centroid, kv_c) != hipSuccess) return hipGetLastError();
  if (hipMalloc(&w.kv_radius, size_t(kMaxKvBlocks) * sizeof(float)) != hipSuccess) return hipGetLastError();
  if (hipMalloc(&w.q_centroid, q_c) != hipSuccess) return hipGetLastError();
  if (hipMalloc(&w.q_weight, size_t(kMaxQueryBlocks) * kIndexHeads * sizeof(float)) != hipSuccess)
    return hipGetLastError();
  if (hipMalloc(&w.block_score, scores) != hipSuccess) return hipGetLastError();
  if (hipMalloc(&w.active_ids, ids) != hipSuccess) return hipGetLastError();
  if (hipMalloc(&w.active_count, size_t(kMaxQueryBlocks) * sizeof(int)) != hipSuccess) return hipGetLastError();
  w.ready = true;
  return hipSuccess;
}

inline int QueryBlockCount(DsaBatch batch, int& qb0) {
  const int first = std::max(0, batch.first);
  const int last = first + std::max(0, batch.queries - 1);
  qb0 = first / kBlockTokens;
  const int qb1 = last / kBlockTokens;
  return std::max(0, qb1 - qb0 + 1);
}

inline hipError_t Prepare(const DsaIndexQuery* query, const DsaIndexPage* pages, DsaBatch batch, hipStream_t stream) {
  auto status = EnsureWorkspace();
  if (status != hipSuccess) return status;
  auto& w = Ws();
  const int n_blocks = (batch.context + kBlockTokens - 1) / kBlockTokens;
  int qb0 = 0;
  const int n_qb = QueryBlockCount(batch, qb0);
  if (n_blocks <= 0 || n_qb <= 0 || n_qb > kMaxQueryBlocks) return hipErrorInvalidValue;
  SummarizeKv<<<n_blocks, 128, 0, stream>>>(pages, batch, n_blocks, w.kv_centroid, w.kv_radius);
  status = hipGetLastError();
  if (status != hipSuccess) return status;
  SummarizeQueries<<<n_qb, 128, 0, stream>>>(query, batch, qb0, n_qb, w.q_centroid, w.q_weight);
  status = hipGetLastError();
  if (status != hipSuccess) return status;
  const auto& cfg = SparsePrefill();
  const dim3 score_grid(n_qb, (n_blocks + 255) / 256);
  ScoreBlocks<<<score_grid, 256, 0, stream>>>(w.kv_centroid, w.kv_radius, w.q_centroid, w.q_weight, batch, qb0, n_qb,
                                              n_blocks, cfg.sink_blocks, cfg.local_blocks, w.block_score);
  status = hipGetLastError();
  if (status != hipSuccess) return status;
  const int visible_blocks = n_blocks;
  const int middle = std::max(0, visible_blocks - cfg.sink_blocks - cfg.local_blocks);
  const int keep = SparsePrefillKeepCount(middle, cfg.keep_ratio);
  SelectBlocks<<<n_qb, 1, 0, stream>>>(w.block_score, batch, qb0, n_qb, n_blocks, cfg.sink_blocks, cfg.local_blocks,
                                       keep, w.active_ids, w.active_count, w.max_keep);
  return hipGetLastError();
}

inline hipError_t ScoreWindow(const DsaIndexQuery* query, const DsaIndexPage* pages, float* scores, DsaBatch batch,
                              int key_start, int key_end, int stride, bool window_local, hipStream_t stream) {
  auto& w = Ws();
  int qb0 = 0;
  const int n_qb = QueryBlockCount(batch, qb0);
  const int cols = window_local ? stride : batch.context;
  hipError_t status = hipSuccess;
  if (window_local || key_start == 0) {
    FillNegInf<<<dim3((cols + 255) / 256, batch.queries), 256, 0, stream>>>(scores, batch, key_start, key_end, cols);
    status = hipGetLastError();
    if (status != hipSuccess) return status;
  }
  const int n_blocks = (batch.context + kBlockTokens - 1) / kBlockTokens;
  ScoreSelectedPages<<<dim3(n_qb, n_blocks), 256, 0, stream>>>(
      query, pages, scores, batch, qb0, w.active_ids, w.active_count, w.max_keep, key_start, key_end, cols,
      window_local);
  return hipGetLastError();
}

}  // namespace detail

inline hipError_t launch_panel_scores_f16(const DsaIndexQuery* query, const DsaIndexPage* pages, float* scores,
                                          DsaBatch batch, dsa_detail::IndexPanelF16* panels, bool pack_keys,
                                          hipStream_t stream, int key_window = 0,
                                          dsa_detail::IndexPanelF16* retained = nullptr) {
  if (!Active(batch.context))
    return launch_dsa_panel_scores_f16(query, pages, scores, batch, panels, pack_keys, stream, key_window, retained);
  if (!batch.valid() || !query || !scores || (!pages && (!batch.idx_segs || !batch.page_ids)))
    return hipErrorInvalidValue;
  if (!batch.queries || !batch.context) return hipSuccess;
  auto status = detail::Prepare(query, pages, batch, stream);
  if (status != hipSuccess) return status;
  const int width = key_window && key_window < batch.context ? key_window : batch.context;
  for (int start = 0; start < batch.context; start += width) {
    const int end = std::min(start + width, batch.context);
    status = detail::ScoreWindow(query, pages, scores, batch, start, end, batch.context, false, stream);
    if (status != hipSuccess) return status;
  }
  return hipSuccess;
}

inline hipError_t launch_index_scores(const DsaIndexQuery* query, const DsaIndexPage* pages, float* scores,
                                      DsaBatch batch, hipStream_t stream) {
  if (!Active(batch.context)) return launch_dsa_index_scores<6, false>(query, pages, scores, batch, stream);
  if (!batch.valid() || !query || !scores || (!pages && !batch.idx_segs)) return hipErrorInvalidValue;
  if (!batch.queries || !batch.context) return hipSuccess;
  auto status = detail::Prepare(query, pages, batch, stream);
  if (status != hipSuccess) return status;
  return detail::ScoreWindow(query, pages, scores, batch, 0, batch.context, batch.context, false, stream);
}

inline hipError_t launch_panel_select_f16(const DsaIndexQuery* query, const DsaIndexPage* pages, DsaBatch batch, int k,
                                          dsa_detail::IndexPanelF16* panels, bool pack_keys, void* select_scratch,
                                          size_t select_scratch_bytes, int** out_ids, hipStream_t stream,
                                          int key_window = dsa_detail::kStreamWindowF16,
                                          dsa_detail::IndexPanelF16* retained = nullptr) {
  if (!Active(batch.context))
    return launch_dsa_panel_select_f16(query, pages, batch, k, panels, pack_keys, select_scratch, select_scratch_bytes,
                                       out_ids, stream, key_window, retained);
  if (!batch.valid() || k <= 0 || k > kDsaTopK || !out_ids) return hipErrorInvalidValue;
  if (!batch.queries) {
    *out_ids = nullptr;
    return hipSuccess;
  }
  if (!select_scratch || (reinterpret_cast<uintptr_t>(select_scratch) & 15u)) return hipErrorInvalidValue;
  if (!batch.context) {
    const size_t need_ids = size_t(batch.queries) * size_t(k) * sizeof(int);
    if (select_scratch_bytes < need_ids) return hipErrorInvalidValue;
    auto* ids0 = static_cast<int*>(select_scratch);
    *out_ids = ids0;
    dsa_detail::select_ids<><<<batch.queries, 256, 0, stream>>>(nullptr, ids0, batch, k);
    return hipGetLastError();
  }
  if (!query || (!pages && (!batch.idx_segs || !batch.page_ids))) return hipErrorInvalidValue;
  const int width = key_window < batch.context ? key_window : batch.context;
  const size_t need_bytes = dsa_detail::dsa_stream_select_bytes(batch.queries, k, width);
  if (select_scratch_bytes < need_bytes) return hipErrorInvalidValue;
  auto* win_scores = static_cast<float*>(select_scratch);
  const size_t scores_floats = size_t(batch.queries) * size_t(width);
  auto* kept_keys = reinterpret_cast<uint32_t*>(win_scores + scores_floats);
  const size_t kept_count = 2 * size_t(batch.queries) * size_t(k);
  auto* kept_ids = reinterpret_cast<int*>(kept_keys + kept_count);
  auto* meta = reinterpret_cast<dsa_detail::StreamSelectMeta*>(kept_ids + kept_count);
  *out_ids = kept_ids;
  const int max_visible = batch.visible(batch.queries - 1);
  const int scan_end = max_visible < batch.context ? max_visible : batch.context;
  auto status = detail::Prepare(query, pages, batch, stream);
  if (status != hipSuccess) return status;
  if (scan_end <= 0) {
    dsa_detail::select_window_merge<<<batch.queries, 256, 0, stream>>>(win_scores, width, 0, 0, true, batch, k,
                                                                      kept_keys, kept_ids, meta);
    return hipGetLastError();
  }
  for (int start = 0; start < scan_end; start += width) {
    const int score_end = std::min(start + width, scan_end);
    status = detail::ScoreWindow(query, pages, win_scores, batch, start, score_end, width, true, stream);
    if (status != hipSuccess) return status;
    const bool last_window = (score_end >= scan_end);
    dsa_detail::select_window_merge<<<batch.queries, 256, 0, stream>>>(
        win_scores, width, start, score_end, last_window, batch, k, kept_keys, kept_ids, meta);
    status = hipGetLastError();
    if (status != hipSuccess) return status;
  }
  return hipSuccess;
}

#endif

}  // namespace crucible::nemochonk::kernels::sparse_prefill
