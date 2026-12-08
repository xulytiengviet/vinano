# ViNano Native Trit Runtime v0.1.2

C99 portable scalar kernel / CPython buffer ABI bridge / PyTorch CPU model orchestration. No external C numeric dependency. Stable public kernel header native/trit.h (ABI 1). VNN1 revision 1 stays unchanged.

For activation X[B,K], packed Q[M,K] and positive scale S[M], Y[b,m]=S[m]*sum(X[b,k]*Q[m,k]). Each Q value is -1/0/+1; product is subtract/skip/add. Global contiguous five-trit bytes, least significant first. Row starts may be unaligned to a byte; handle head/tail separately. Accumulation double then convert float32; not bit-identical to reference BLAS. No heap allocation in kernel, 1280-byte local LUT. Caller owns buffers, non-overlapping output, stable contents during invocation, native float32 alignment, no gradients. Invalid lengths, overflow, illegal bytes, padding and scales rejected. Python buffer wrapper requires contiguous native float32/uint8 and writable output.

Native load validates checksums and format, constructs model on meta device (no dense Linear allocation), installs PackedLinear modules, assigns FP32 non-linear tensors. Runtime retains packed Linear weights + scales. Training continues on master weights, reference load unchanged. Native backend explicitly CPU only; attention, LayerNorm, embeddings, logits and generation still PyTorch. Not a stand-alone LLM in C or a hardware-certified MCU runtime.

Build: pip install -e . (or pip install . from outside checkout for use). Windows needs MSVC Build Tools; Linux GCC; macOS command-line tools. C ABI alone: cc -std=c99 -O3 -c native/trit.c. The CI tests the extension on three OS and standalone C under ASan/UBSan.

Validation: all 243 valid byte values and 13 invalid values, nonaligned rows, multiple batch shapes, invalid scales/lengths/buffer alias, model logits tolerances, generation parity for deterministic smoke model, resident tensor bytes and latency. No trained-model accuracy or speedup claim. Native scalar may be slower than BLAS. Hardware measurements must record backend, device, thread count, model digest, prompt, latency and actual peak memory. A lower-bound estimate is not deployment certification.

Next: cache blocking, SIMD dispatch, activation INT8 with independently validated quantization error, KV cache, standalone C/Rust runtime, signed artifacts and real device tests. Do not claim direct compatibility with trit-engine/BitNet formats until adapter conformance passes.

## v0.2.3 optional LUT scratch path
For K=32..4096 and M>=32, the C kernel uses separable 2-trit/3-trit activation sum tables, sharing packed-byte lookups over up to eight batch rows. Optional bounded heap scratch (at most 4096*36*8*sizeof(double), about 9 MiB); scalar no-heap path retained for small dimensions and allocation failure. No dense weights. Summation order differs; parity tested within tolerance. Do not infer MTP speedup or MCU suitability without measurements. Earlier no-heap statement applies to original scalar path only.
