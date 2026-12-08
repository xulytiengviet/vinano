# ViNano Core v0.1.1 — normative contract

- Token IDs: PAD=0, BOS=1, EOS=2, SEP=3, UTF-8 bytes=4..259, vocabulary surfaces=260..4095. Exact Unicode roundtrip for valid input and encoded tokens. Generated arbitrary byte tokens may decode with replacement. Base27 rolling group is a hashed feature, not a reversible encoding. Converter blob 1d9d336bf19d8aa59807761cf02f99f35718748e.
- Training: causal response-only CE; no teacher logits, OPD or RL. Normalized prompt groups cannot cross split; exact duplicate pairs removed. No claim of semantic duplicate detection. Truncation counts in report. No pretrained model, checkpoint resume or external test set.
- Quantization: per-row absmean scale clamped >=1e-8, round ties-to-even, clamp [-1,1], STE. Activation FP32. Each packed byte = sum((q[i]+1)*3^i), i=0..4; zero trit padding; bytes 243..255 invalid. Test vector [-1,0,1,-1,1] -> 183. 
- Bundle: ZIP_STORED NPZ, meta uint8 JSON UTF-8, format VNN1, revision 1, preset/context/tokenizer/quant/sha256; linear arrays .trit uint8 and .scale little-endian FP32, other arrays little-endian FP32. Per-tensor SHA256 of C-order raw bytes; checks corruption, NOT authenticity. No arbitrary code deserialization. Bounded archive/header, exact tensor inventory, finite scales/weights. Loaded weights are dequantized reference weights, export from loaded weights prohibited. Legacy opt-in only for trusted sources.
- Offline reference CPU: no API, no Node needed after bundle exists. No native packed compute, no KV cache, no MCU certification. Generation stops at context budget.
- Teacher: explicitly authorized endpoint; HTTPS or loopback HTTP, no redirects, secret from environment, request cap per invocation, single writer lock, provenance prevents accidental mixing teachers. Not a service hardened for untrusted endpoints; use locally and restrict outbound access.
- Quality gates: CI/unit tests are engineering evidence only; heldout NLL is not task quality or product certification. Versioned report binds dataset and bundle hashes, configuration and seed (not guaranteed bitwise cross-platform).

## v0.1.2 native backend (additive; prior section is the historical v0.1.1 baseline)
VNN1 revision 1 unchanged. Packed Linear C ABI v1 reads global row-major trits; Python CPU orchestration uses meta construction and assigns only non-quantized tensors plus packed buffers. Explicit native selection, no silent fallback; reference retained for conformance. See NATIVE.md.

## v0.2.3 shared linguistic and native contracts
See TINYKK.md for frozen TinyKk feature interchange (not token/weight compatibility). VNN1 revision 1 and C ABI 1 unchanged. Native LUT path may allocate bounded scratch, with scalar fallback. v0.2.2 adds KV cache and shard-boundary resume. Current acceptance evidence is version-specific; see STATUS-2026-12-08.md and Actions.
