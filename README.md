# ViNano v0.2.3 — Vietnamese Nano Distillation SDK

Framework thực nghiệm tạo Student tiếng Việt 10–50M tham số, từ dữ liệu do người dùng sở hữu hoặc Teacher API cho phép chưng cất. Không yêu cầu tải checkpoint Teacher. Không bảo đảm năng lực LLM tổng quát; tập ví dụ chỉ kiểm tra đường ống.

## Cài đặt (Windows / Linux / macOS)

Yêu cầu Python 3.10–3.12, Node.js 18+ để xây tokenizer, PyTorch (CPU hoặc CUDA), trình biên dịch C (Windows MSVC Build Tools, Linux GCC/Clang, macOS Xcode CLI tools). Cài từ mã nguồn:

    git clone https://github.com/xulytiengviet/vinano
    cd vinano
    python -m venv .venv

Windows PowerShell: chạy .\.venv\Scripts\Activate.ps1. Linux/macOS: source .venv/bin/activate.

    python -m pip install .
    vinano init

Sửa teacher.json: base_url (đến trước /chat/completions, ví dụ endpoint OpenAI-compatible do bạn vận hành), model, max_calls, max_tokens. Chỉ đặt distillation_authorized=true nếu giấy phép/điều khoản cho phép dùng đầu ra huấn luyện Student. Không đưa khóa vào JSON. PowerShell: $env:VINANO_API_KEY="YOUR_KEY"; bash: export VINANO_API_KEY="YOUR_KEY".

    vinano distill --config teacher.json --prompts examples/prompts.jsonl --data teacher-data.jsonl --out models/vi.vnn --preset nano10 --steps 1000

Lệnh này thu thập dữ liệu có giới hạn, tái sử dụng các prompt đã thu thập, huấn luyện response-only, đo NLL holdout, xuất trọng số tam phân đóng gói và báo cáo. Có thể thay prompts bằng tập chuyên ngành. Dữ liệu JSONL nội bộ có hai trường prompt, answer; không cần API:

    vinano train --data teacher-data.jsonl --out models/vi.vnn --preset nano30 --steps 1000 --device cpu

Nếu đã cài PyTorch CUDA phù hợp thì dùng --device cuda. Không cần mạng hoặc Node.js để suy luận sau khi đã cài SDK:

    vinano chat --model models/vi.vnn --prompt "Giải thích cảm biến là gì."

## Kiến trúc

- Student causal Transformer với tied embedding, 3 cấu hình nano10/nano30/nano50 (số tham số thực phụ thuộc vocabulary/context). smoke chỉ cho CI.
- Tokenizer tối đa 4096 token, giữ nguyên Unicode gốc qua byte fallback, phân biệt các surface collision; CVNSS4.0 + Base27 rolling group cung cấp shared embedding feature, không đánh đồng mã CVNSS với từ gốc.
- CVNSS converter được tái sử dụng nguyên blob 1d9d336bf19d8aa59807761cf02f99f35718748e từ xulytiengviet/B27; người dùng cung cấp bản trùng blob. 
- QAT absmean per-row, STE; 5 balanced trits/byte (1.6 bit/trọng số linear) + FP32 scale. Embedding, norm, position lưu FP32.
- VNN1 revision 1 NPZ không pickle, giới hạn archive và xác minh SHA-256 từng tensor (không phải chữ ký số); chỉ nạp model đáng tin cậy. Native CPU packed MatMul đọc trực tiếp trit, không giải nén toàn bộ Linear weights. Reference FP32 vẫn có để đối chiếu. Attention, embedding, norm và activation vẫn dùng PyTorch FP32; không tương thích GGUF/BitNet.
- Teacher API chỉ học câu trả lời cuối cùng (sequence-level SFT). Không nhận logit đầy đủ, không giả mạo KL/OPD/RL. Không huấn luyện trên API có điều khoản cấm.
- NLL holdout chia theo prompt, không phải benchmark độc lập; không có pretrained checkpoint, không tuyên bố chất lượng.

## Chạy thử không cần API

    vinano train --data examples/offline.jsonl --out models/smoke.vnn --preset smoke --steps 20 --context 32 --batch-size 2
    vinano chat --model models/smoke.vnn --prompt "Xin chào" --max-new 8

Đây chỉ là dữ liệu tự viết để kiểm tra pipeline; không dùng để đánh giá chất lượng. Khi cần Student thật, hãy dùng corpus/prompt đủ lớn, preset nano10/nano30/nano50 và đánh giá độc lập.

## Kiểm tra ngân sách thiết bị và benchmark

    vinano estimate --preset nano50 --flash-kib 8192 --ram-kib 1024
    vinano benchmark --model models/smoke.vnn --prompt "Xin chào" --repeats 5 --threads 1

estimate chỉ là cận dưới; không chứng nhận phần cứng. benchmark đo latency CPU thực tế, không suy diễn energy, accuracy hoặc SRAM. VNN1 revision 1 yêu cầu checksum; file 0.1.0 không có checksum chỉ nạp qua Python load(path, allow_legacy=True), với nguồn tin cậy. Không tái lượng tử hóa file đã nạp. API max_calls là giới hạn mỗi lần chạy; không phải tổng ngân sách tài khoản. Nếu tiến trình bị kill, kiểm tra dữ liệu và không còn writer trước khi xóa lock.

Xem [CORE contract](docs/CORE.md) và [Edge acceptance](docs/EDGE.md).

## Native runtime (v0.1.2)

    python -m pip install -e .
    vinano chat --model models/smoke.vnn --prompt "Xin chào" --backend native
    vinano benchmark --model models/smoke.vnn --prompt "Xin chào" --backend native
    vinano benchmark --model models/smoke.vnn --prompt "Xin chào" --backend reference
    vinano estimate --preset nano50 --backend native --flash-kib 32768 --ram-kib 32768

CLI chat và benchmark mặc định native; Python bundle.load mặc định reference để giữ API cũ. Không fallback âm thầm. C kernel portable C99, ABI 1, scalar không cấp phát heap; LUT v0.2.3 dùng scratch giới hạn tối đa 9 MiB, không materialize Linear FP32, dùng LUT và cộng/trừ trên activation FP32 với tích lũy double. Không tuyên bố tăng tốc: kernel scalar có thể chậm hơn BLAS tối ưu. Không cần huấn luyện lại model VNN1 revision 1. Chưa hỗ trợ MCU full runtime, SIMD, INT8 activation; KV cache có từ v0.2.2. Xem [NATIVE.md](docs/NATIVE.md).

## VAI-inspired staged training v0.2

    vinano pipeline --config examples/pipeline.json

Edit data paths and output directory first. Corpus JSONL uses text; SFT/RLVR uses prompt/answer. Each stage saves master weights, reports Vietnamese/replay/task NLL, and exports a native-compatible candidate. See [VAI adaptation contract](docs/VAI_ADAPTATION.md). Text-only Teacher API answers can populate SFT, not true token-level OPD. Optional OPD requires same-tokenizer authorized local teacher. MTP healing is available as an independent draft sidecar (see below). Use existing distill command for simple sequence-only training.

## Vcorplus + MTP + held-out science (v0.2.1)

    vinano vcor-train --root corpus-cache --fetch --out runs/full --preset nano10 --context 128 --epochs 1
    vinano mtp-heal --model runs/full/model.vnn --prompts examples/prompts.jsonl --out runs/full/draft.npz
    vinano science --root corpus-cache --fetch --model runs/full/model.vnn --split test
    vinano science-ud --cache corpus-cache/ud --fetch --model runs/full/model.vnn
    vinano mtp-bench --model runs/full/model.vnn --draft runs/full/draft.npz --prompts examples/mtp-eval.jsonl

Training uses pinned Vcorplus-20M manifest and shard hashes. Full train split only; no test examples in tokenizer/training. This is language pretraining, not an instruct model. Corpus streaming uses bounded batches; no replay in this standalone command (the staged pipeline retains replay). For short pilot set --max-steps 16 --max-shards 1. Full epoch may require substantial compute. MTP uses frozen final bundle, sampled on-policy future tokens and independent offset projections, not the exact recursive Nemotron head; verified greedy decoding is experimental and may be slower. Science is held-out same-corpus NLL, not independent external peer review. See docs/RESEARCH.md.

## Complete epoch and cached MTP gate (v0.2.2)

    vinano full-epoch --root corpus-cache --fetch --out runs/full --preset nano10 --context 128 --batch-size 32 --threads 4

Rerun the same command and output directory to resume from the last committed shard. GPU option --device cuda. Per-shard atomic model + optimizer checkpoint; partial coverage is never full epoch. Use trusted resume files. Full workflow stops at a shard boundary after budget and uploads progress; manually resume using prior run ID. No claim of full training until coverage gate passes.

MTP benchmark now compares cached greedy versus cached draft decoding with warmup and alternating paired runs. A speed gate requires >=100 generated tokens, nonzero draft acceptance, median >=1.10x and all paired repeats >1x. No speed guarantee. See docs/INDEPENDENT_REVIEW.md.

## Shared TinyKk linguistic core

    vinano tinykk-contract
    vinano tinykk-contract --text "Hòa AI tiếng Việt"
    vinano tinykk-contract --model runs/full/model.vnn

[TinyKk website](https://xulytiengviet.github.io/TinyKk/) · [Compatibility contract](docs/TINYKK.md). Frozen TinyKk feature IDs, exact Unicode interchange and tokenizer-bound vocabulary crosswalk. Separate token/model/native ABI; existing VNN1 weights unchanged. No automatic migration to structured neural embedding.

## Test

    python -m unittest discover -s tests -v

## Hệ sinh thái / định hướng

[Student](https://github.com/xulytiengviet/Student), [Tokenizer](https://github.com/xulytiengviet/Tokenizer), [trit-engine](https://github.com/xulytiengviet/trit-engine), [Vcorplus](https://github.com/xulytiengviet/Vcorplus), [B27](https://github.com/xulytiengviet/B27). Hiện tích hợp mã converter B27; các dự án khác là điểm kết nối tương lai, chưa liên kết runtime. Cần kiểm tra giấy phép dữ liệu và mã bên thứ ba trước phân phối.

Giai đoạn tiếp theo: corpus pretraining, checkpoint/resume, independent evaluation, on-policy preference feedback, cross-tokenizer alignment, SIMD/native full runtime, model cards.

## Unified CVNSS4.0 ecosystem — contract v1

CVNSS4.0 là DNA ngôn ngữ; Base27 và Trit là nền tảng toán học; TinyKk là lõi trí tuệ cấu trúc; ViNano là nhà máy huấn luyện và chưng cất mô hình sinh; KiFa là cơ chế suy luận; Vcorplus là nền tảng dữ liệu; KokaKola là hướng phát triển compiler và native execution.

**Vai trò của kho này:** Nhà máy huấn luyện và chưng cất mô hình sinh. Tái sử dụng adapter feature ABI 2 và Vcorplus đã khóa; giữ nguyên tokenizer, VNN1, native ABI và checkpoint hiện hữu. Không tự động chuyển trọng số TinyKk.

[Hợp đồng máy đọc v1.0.0 (immutable revision)](https://github.com/xulytiengviet/TinyKk/blob/322d3dea0b97df5a0da448cdecf4a9a5ebca7b6c/specs/unified-ecosystem.v1.json) · [Registry hiện hành](https://github.com/xulytiengviet/TinyKk/blob/main/specs/unified-ecosystem.v1.json) · [Verifier](https://github.com/xulytiengviet/TinyKk/blob/main/scripts/verify_unified_ecosystem.py).

Trao đổi nguyên văn CQN/UTF-8 và feature IDs có fingerprint; token IDs, trọng số, model ABI, wire formats và native ABI vẫn độc lập. Các pin và giấy phép hiện hữu giữ nguyên. Hợp đồng kiến trúc không phải bằng chứng CI, huấn luyện, hiệu năng hay tương thích runtime hoàn chỉnh.

## Cơm federation extension v1
[Cơm](https://github.com/xulytiengviet/com) supplies the shared Vcorn/CVNSS4.0 data and feature contract. [TinyKk](https://github.com/xulytiengviet/TinyKk) is LLS teacher; ViNano owns the reference generative architecture. See [candidate distillation bridge](docs/COM-FEDERATION.md). Existing model and checkpoint ABIs are unchanged.
