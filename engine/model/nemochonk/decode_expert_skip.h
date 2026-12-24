// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ops.h"
#include "schema.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#ifdef __HIPCC__
#include "../../gfx1151/common.h"
#define NEMO_SKIP_HD __host__ __device__
#else
#define NEMO_SKIP_HD
#endif

namespace crucible::nemochonk {

// SlimWise decode-only routed-expert skip (arXiv:2609.34117). Prefill never
// consults this config. Shared experts stay on the dense FFN path.
struct DecodeExpertSkipConfig {
  int top_k = 0;            // 0 = disabled; else keep this many routed experts.
  float min_weight = 0.f;   // 0 = disabled; drop weight < threshold * max_weight.
  int min_k = 2;            // Floor for dynamic weight pruning.
  constexpr bool Enabled() const noexcept { return top_k > 0 || min_weight > 0.f; }
};

inline DecodeExpertSkipConfig ValidateDecodeExpertSkip(DecodeExpertSkipConfig cfg) {
  if (cfg.top_k < 0) throw std::invalid_argument("--decode-expert-top-k must be >= 0");
  if (!std::isfinite(cfg.min_weight) || cfg.min_weight < 0.f)
    throw std::invalid_argument("--decode-expert-min-weight must be finite and >= 0");
  if (cfg.min_k < 1) throw std::invalid_argument("--decode-expert-min-k must be >= 1");
  return cfg;
}

// Keep ranked slots [0, keep). Dropped slots become sentinel -1 with weight 0.
// Surviving weights are scaled so their sum matches the pre-prune sum.
NEMO_SKIP_HD inline void SkipDecodeExpertRow(int* ids, float* weights, int k, DecodeExpertSkipConfig cfg) {
  if (k < 1 || !cfg.Enabled()) return;
  float orig = 0.f, peak = 0.f;
  for (int i = 0; i < k; ++i) {
    orig += weights[i];
    peak = weights[i] > peak ? weights[i] : peak;
  }
  int keep = k;
  if (cfg.top_k > 0 && cfg.top_k < keep) keep = cfg.top_k;
  if (cfg.min_weight > 0.f && peak > 0.f) {
    const float cut = cfg.min_weight * peak;
    int kept = 0;
    for (int i = 0; i < keep; ++i)
      if (weights[i] >= cut) ++kept;
    const int floor = cfg.min_k < keep ? cfg.min_k : keep;
    if (kept < floor) kept = floor;
    keep = kept;
  }
  if (keep >= k) return;
  float kept_sum = 0.f;
  for (int i = 0; i < keep; ++i) kept_sum += weights[i];
  const float scale = kept_sum > 0.f ? orig / kept_sum : 1.f;
  for (int i = 0; i < keep; ++i) weights[i] *= scale;
  for (int i = keep; i < k; ++i) {
    ids[i] = -1;
    weights[i] = 0.f;
  }
}

inline void SkipDecodeExpertRowsHost(int* ids, float* weights, int rows, int stride, DecodeExpertSkipConfig cfg) {
  if (!cfg.Enabled() || rows < 1 || stride < 1) return;
  for (int r = 0; r < rows; ++r) SkipDecodeExpertRow(ids + r * stride, weights + r * stride, stride, cfg);
}

#ifdef __HIPCC__
__global__ void SkipDecodeExpertUniformKernel(int* ids, float* weights, int rows, int stride,
                                             DecodeExpertSkipConfig cfg) {
  const int row = int(blockIdx.x);
  if (row >= rows || threadIdx.x) return;
  SkipDecodeExpertRow(ids + row * stride, weights + row * stride, stride, cfg);
}

template <class Plan>
__global__ void SkipDecodeExpertPlanKernel(Plan plan, int* ids, float* weights, DecodeExpertSkipConfig cfg) {
  const int row = int(blockIdx.x);
  if (row >= plan.rows || threadIdx.x) return;
  SkipDecodeExpertRow(ids + plan.Offset(row), weights + plan.Offset(row), plan.Width(row), cfg);
}

inline void LaunchSkipDecodeExperts(int* ids, float* weights, int rows, int stride, DecodeExpertSkipConfig cfg) {
  if (!cfg.Enabled() || rows < 1 || stride < 1 || !ids || !weights) return;
  SkipDecodeExpertUniformKernel<<<rows, 32>>>(ids, weights, rows, stride, cfg);
  HIP_OK(hipGetLastError());
}

template <class Plan>
inline void LaunchSkipDecodeExperts(const Plan& plan, int* ids, float* weights, DecodeExpertSkipConfig cfg) {
  if (!cfg.Enabled() || plan.rows < 1 || !ids || !weights) return;
  SkipDecodeExpertPlanKernel<<<plan.rows, 32>>>(plan, ids, weights, cfg);
  HIP_OK(hipGetLastError());
}
#endif

inline bool DecodeSkipLive(DecodeExpertSkipConfig cfg, bool prefill) noexcept {
  return cfg.Enabled() && !prefill;
}

inline void ApplyDecodeExpertSkip(int* ids, float* weights, int rows, int stride,
                                  DecodeExpertSkipConfig cfg, bool prefill) {
  if (!DecodeSkipLive(cfg, prefill)) return;
#ifdef __HIPCC__
  LaunchSkipDecodeExperts(ids, weights, rows, stride, cfg);
#else
  SkipDecodeExpertRowsHost(ids, weights, rows, stride, cfg);
#endif
}

template <class Plan>
inline void ApplyDecodeExpertSkip(const Plan& plan, int* ids, float* weights,
                                  DecodeExpertSkipConfig cfg, bool prefill) {
  if (!DecodeSkipLive(cfg, prefill)) return;
#ifdef __HIPCC__
  LaunchSkipDecodeExperts(plan, ids, weights, cfg);
#else
  for (int r = 0; r < plan.rows; ++r)
    SkipDecodeExpertRow(ids + plan.Offset(r), weights + plan.Offset(r), plan.Width(r), cfg);
#endif
}

}  // namespace crucible::nemochonk
#undef NEMO_SKIP_HD
