// Lossless NemoChonk decode/MTP controls. Draft length and draft attention
// change only proposals; the target verifier keeps the output distribution.
#pragma once

#include <algorithm>

namespace crucible::nemochonk {

inline constexpr int kDefaultMtpAttnWindow = 8192;

// Window the MTP drafter once the committed prefix exceeds `window`.
// `window <= 0` keeps the stock full-prefix draft index.
inline int DraftAttnWindow(int configured, int context) {
  if (configured <= 0 || context <= configured) return 0;
  return configured;
}

// Trim draft horizon from recent acceptance and active concurrency.
// Never raises depth above the stock cap. A depth of 0 disables drafts
// for this pass only.
inline int AdaptDraftDepth(int depth, int active, float accept_ema, bool enabled) {
  if (!enabled || depth <= 1) return depth;
  if (accept_ema < 0.30f) return std::max(1, depth - 2);
  if (accept_ema < 0.45f || (active >= 4 && accept_ema < 0.55f)) return std::max(1, depth - 1);
  return depth;
}

inline int AdaptLookupDepth(int depth, float accept_ema, bool enabled) {
  if (!enabled || depth <= 2) return depth;
  if (accept_ema < 0.35f) return std::max(2, depth / 2);
  return depth;
}

inline float UpdateAcceptEma(float ema, int accepted, int proposed) {
  if (proposed <= 0) return ema;
  const float sample = float(std::max(0, accepted)) / float(proposed);
  return 0.80f * ema + 0.20f * sample;
}

}  // namespace crucible::nemochonk
