# TinyKk / ViNano compatibility contract v1

TinyKk upstream 64ebf8232de76f4a71bdf519ad256ccec90ea700, MIT (Long Ngo). The exact upstream Torch-free linguistic.py, core_contract.py and cvnss_rules.v1.json are vendored with license. Verify full 23,361 surface mapping, rules and ordered inventory SHA-256 and the ViNano converter SHA. Windows checkout preserves normative bytes. No import of optional third-party runtimes.

Shared feature ABI tinykk.structured/2: onset, untoned rime, true written tone, surface ID; sizes 26/174/8/23363; UNK=0 BOS=1; zero onset=2; literal/case policy from upstream. Exact feature IDs are portable; embeddings/weights are not. The raw CQN text and offsets are retained, including whitespace, unknowns and decomposed Unicode. Byte offsets are NOT implied (offsets are Python Unicode codepoints). CVSS ambiguity stays with TinyKk/TriNet/KiFa candidate graph, not an automatic inverse.

ViNano token ABI: PAD/BOS/EOS/SEP=0/1/2/3, UTF-8 bytes 4..259, surfaces >=260. TinyKk token ABI: letters 0..25, space 26, bytes 27..282, BOS/EOS/PAD=283/284/285. Transfer text or canonical feature rows, never raw IDs. ViNano VNN1 keeps globally packed row-major weights, per-row FP32 scale and FP32 activations; TinyKk T5 uses row packing, per-matrix scale and INT8 inputs. Same ternary digit ordering does NOT imply wire/ABI compatibility. Models also differ in transformer layout, embeddings and vocab; never load TinyKk weights into VNN1.

Commands: vinano tinykk-contract; vinano tinykk-contract --text "Hòa AI tiếng Việt"; vinano tinykk-contract --model model.vnn. Last command exports per-vocabulary feature rows bound to tokenizer digest. This is a working feature interchange adapter, not a replacement of legacy ViNano hashed feature embedding. A new four-component neural ViNano model needs new model ABI, training and ablation. Keep currently running full-epoch checkpoint unchanged.

TinyKk handles linguistic constraints, restoration and exact lattice search; ViNano handles generative training, VNN1 and native inference. Vcorplus version pinned in each run; independent evaluation does not transfer between checkpoints. See CI and open replication issue for actual evidence.

Upstream blob equality verified for all three vendored core files at the pinned commit. Interchange is additive, and does not change the currently running full-epoch configuration or any existing model tensor shapes.
