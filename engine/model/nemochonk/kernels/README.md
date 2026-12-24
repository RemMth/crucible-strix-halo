# `engine/model/nemochonk/kernels`

Standalone gfx1151 Wave32 HIP kernels for NemoChonk Nano: packed MXFP4 decode and WMMA prefill, packed MXFP8 trunk projections, Wave32 BF16 Huffman-in-LDS GEMV and row restoration, fused 3-Householder GDP recurrence, and FP8 Lightning indexer plus split-K sparse MQA.

`sparse_prefill.h` is the opt-in long-context DSA prefill path. When `--sparse-prefill-min-ctx` is 0 the dense indexer launchers run unchanged. When the flag is set and `kv_len` reaches that length, each query block scores 64-token KV pages from centroids plus an RBS radius, keeps sink, local, and top middle pages, and the sparse scorer loads and WMMA-scores only those pages. GDP mixers, decode, draft layers, short prefills, and exact mode stay dense.
