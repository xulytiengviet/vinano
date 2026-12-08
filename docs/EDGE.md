# Edge deployment acceptance (v0.1.1)

Five-layer co-design: input/preprocessing; model/QAT; execution runtime; flash/SRAM/PSRAM placement; lifecycle/update. v0.1.1 covers text input, training, reference CPU runtime, bundle validation and resource lower bounds. Native runtime, signed OTA, sensors and energy measurement are not implemented.

| Profile | Proposed target (not measured) | ViNano v0.1.1 |
|---|---|---|
| PC CPU offline | task-specific heldout score, measured latency and peak RAM | reference runtime, latency benchmark |
| Rice disease camera ESP32-S3 | 96x96 gray, >=95% accuracy, <=350 KB model, <=200 ms/image | requires CNN/image dataset and MCU runtime |
| Motor predictive maintenance | >=95% accuracy, <=10 KB model, <=0.3 Wh/day, critical fault detection <1.1 s | requires signal features, small classifier and real-time runtime |
| Wearable voice commands | >=95% command accuracy, <=100 ms after command, <=5% battery/day | requires audio frontend, separate compact model, device tests |

These are targets from the supplied design brief, not verified published benchmark results or universal thresholds. A 40–50M model alone requires at least 8–10 MB at five trits per byte before scales/other tensors; 1 MB SRAM does not imply it can run. Flash capacity and bandwidth, activations, runtime, battery and latency all matter. Use vinano estimate to reject incompatible budgets; a positive budget check does NOT certify feasibility. Do not label CPU measurements MLPerf Tiny compliant. Record task dataset/split, device/clock, firmware/runtime versions, actual flash/peak SRAM/PSRAM, p50/p95 latency, energy per inference, error rate, temperature and update rollback before release. Signed OTA, native packed matmul and independent validation are future gates.

## v0.1.2 update
Portable C packed Linear operator and CPU PyTorch integration now implemented. This is not an MCU inference engine. Native estimate reports persistent weight payload lower bound; memory for activations, allocator, transient loading, runtime and firmware is excluded.
