# PSHE Studio — المحرك التنبؤي الهولوغرافي

## Quick start / تشغيل سريع

On Windows, run `start_studio.bat`. Python 3.10+ and the packages in
`requirements.txt` are installed into a local `.venv`. No model weights are
bundled. For GGUF text generation, install the optional backend into that same
environment with
`.venv\Scripts\python.exe -m pip install -r requirements-gguf.txt`;
`llama-cpp-python` may require platform-specific setup.

To optionally download the tested BLOOM-560M checkpoint (about 1.1 GB), run
`Download-Test-Model.ps1` and confirm the prompt. Then initialize the resulting
`models\bloom-560m` folder in Studio.

## المؤسس ورئيس فريق التطوير / Founder & Lead Architect

**محمد حسام العزام (Mohammed Hussam Al-Azzam)** طالب ومطور يمتلك مجموعة من
أدوات ومشاريع الذكاء الاصطناعي الكبيرة. ويُعد **PSHE / PSHE Studio** من أبرز
مشاريعه الهندسية المبتكرة.

**Mohammed Hussam Al-Azzam** is a student and developer with a portfolio of
large-scale AI tools and projects. **PSHE / PSHE Studio** is one of his
prominent engineering projects.

Attribution fingerprint: **Mohammed Hussam Al-Azzam | محمد حسام العزام**.
The project is available under the permissive MIT License; users may download,
use, modify, and redistribute it while retaining the copyright and permission
notice as required by that license.

**PSHE Studio — Founded & Engineered by Mohammed Hussam Al-Azzam (محمد حسام العزام) & Team**

PSHE is an experimental, disk-backed inference prototype. Its direct loader
builds selected Hugging Face model structures on PyTorch's `meta` device, reads
Safetensors tensor ranges by indexed byte offsets using `mmap`, executes a
module, then releases that module's parameters back to `meta`. Embeddings and
the output projection are read by row/chunk. A SQLite B-tree indexes tensor
names, shard files, and byte ranges; it is an address index, not a semantic
knowledge base or a way to answer questions from dormant model weights.

> **Scope and limits:** BLOOM-560M is the only end-to-end inference path tested.
> Llama, Qwen2/Qwen2-MoE, and Mistral are recognized but not validated here.
> Safetensors shard indexing is implemented, but multi-shard inference has not
> been verified. GGUF files and numbered shards can be inspected, indexed, and
> dequantized in bounded tensor chunks for F16/BF16/F32, Q4_0, Q4_K, Q5_K,
> Q6_K, Q8_0, and IQ4_XS. Optional GGUF text generation uses the upstream
> `llama-cpp-python` runtime; it is not the PSHE mmap tensor executor and does
> not implement active-expert routing. Q4_K_M is a mixed quantization preset, not a single GGML
> tensor type. No 400B–600B checkpoint has been tested or certified. mmap does
> not guarantee a 1.5GB memory ceiling or remove the compute and I/O costs.

## Measured results

Measurements below are from this prototype on the cached BLOOM-560M checkpoint
and local Windows environment. They are workload- and machine-specific.

| Test | Result |
|---|---:|
| BLOOM reference-vs-direct-mmap final-logit cosine | 0.999899 |
| Direct-mmap Peak RSS, 32 generated tokens (measured run) | 0.853 GB |
| Studio chat API Peak RSS (4-token run after repetition fix) | 0.852 GB |
| Direct-mmap generation speed, 32-token run | 1.93 tokens/s |
| Studio chat API generation speed (4-token run after repetition fix) | 0.789 tokens/s |
| Studio chat API tree lookup (4-token run after repetition fix) | 5.8 µs |
| Server process RSS after request cleanup | 0.206 GB |
| GGUF Studio API smoke test, 15M fixture (one run) | 0.291 GB RSS, 225.18 tokens/s |
| GGUF Studio tree lookup (same run) | 39.6 µs |
| Real-checkpoint tree lookup | approximately 5.8–13.5 µs |
| Synthetic tree stress | 10,000,001 nodes (10M leaves) |
| Synthetic tree build / database size | 8.86 s / 132.15 MB |
| 10M-node synthetic index lookup / Peak RSS | 41.9 µs / 46.3 MB |

The updated Studio chat run generated `Hi, I am` without the previous repeated
greeting. It used 0.852 GB Peak RSS and 0.789 tokens/s for a 4-token request.
The server process returned to 0.206 GB RSS after immediate request cleanup.
These results do not imply general accuracy or speed for other models or larger
generation lengths.

## 400B Turbo Sparse Mode (experimental)

The optional `--turbo-sparse` path measures hidden-state cosine delta in the
middle half of Transformer layers and skips the next layer when delta is below
`0.015`. For MLP output projections (`down_proj`, plus BLOOM's equivalent), it
chooses the top 35% input columns by mean activation magnitude across the
current tokens, then reads/computes those columns in bounded mmap chunks. The
Studio toggle is enabled only for Safetensors checkpoints.

This mode is approximate: it can change logits and generated text, and it may
be slower for smaller models due to selection and sparse-read overhead. On the
local BLOOM-560M smoke test, a forced threshold of `1.0` skipped 18 layer calls
over three forward passes, selected about 35% of MLP columns, and generated two
tokens at 0.39 tokens/s with 0.687 GB Peak RSS. This verifies execution only;
it is not a speedup comparison and does not demonstrate 400B performance.

```powershell
python run_pshe.py --model_path "C:\path\to\bloom-560m" `
  --prompt "hello" --new-tokens 2 --turbo-sparse `
  --skip-threshold 0.015 --active-column-fraction 0.35
```

## صمام التهدئة وحماية الاستقرار

يرفض `/api/chat` الطلبات المتزامنة والطلبات خلال **20 ثانية** بعد انتهاء
المعالجة برمز `429`، ويعيد `remaining_seconds` و`Retry-After`. تعرض الواجهة
عداداً تنازلياً بالإنجليزية أو العربية. يُشغّل استدلال Safetensors وGGUF في
عمليات فرعية قابلة للإنهاء عند تجاوز مهلة الاستجابة البالغة 300 ثانية؛ وتُمسح
تقارير التشغيل المؤقتة بعد قراءتها.

تراقب `stability_guardian.py` ذاكرة العملية الإضافية مقارنةً بخط أساس العملية
وتوقف الاستدلال عند بلوغ RAM المتاحة للنظام 200 MiB أو أقل، أو عند تجاوز
ميزانية RSS الإضافية التي يحددها المستخدم، بعد محاولة جمع القمامة؛ خفض ميزانية
العملية قد يوقف الطلب قبل حد 200 MiB. كما تخفض أولوية عملية الاستدلال
وتحاول ترك نواة CPU متاحة للنظام، وتطبق مهلة 300 ثانية لكل طبقة في محرك
Safetensors. هذه إجراءات احترازية تعاونية وليست ضماناً ضد OOM أو تجمد الجهاز؛
ولا يستطيع البرنامج قتل استدعاء أصلي عالق داخل مكتبة خارجية بأمان.

بعد الرد، تُزال رسالة المستخدم من DOM وسجل المتصفح، ويُفرّغ طلب الخادم
والتقارير المؤقتة وتُستدعى `gc.collect()`. يبقى الرد الحالي ظاهراً حتى بدء
السؤال التالي. لا يمكن ضمان تصفير بايتات الذاكرة فعلياً: Python والمكتبات
الأصلية ومخصص الذاكرة ونظام التشغيل قد يحتفظون بصفحات مُحررة. فحص الذاكرة في
جناح الضغط هو مقارنة RSS ضمن هامش قابل للضبط، وليس إثباتاً رياضياً لـ«صفر
تسرب».

لتشغيل جناح الاختبار على خادم محلي ونموذج مهيأ، يستخدم افتراضياً عشرة أسئلة
عربية وإنجليزية مع انتظار صمام العشرين ثانية بين الطلبات:

```powershell
python stress_filter_benchmark.py --base-url http://127.0.0.1:8765
```

أو أضف `--model-path "C:\path\to\bloom-560m"` لتهيئة النموذج قبل الاختبار.
الاختبار يستغرق على الأقل نحو 200 ثانية بسبب فترات التهدئة، إضافةً إلى زمن
التوليد. هامش RSS الافتراضي 128 MiB ويمكن ضبطه عبر
`--memory-tolerance-mb`.

## Device profile and RAM setting

Studio reports total and available RAM, CPU cores, and detected GPU support.
The RAM slider sets a cooperative circuit-breaker budget for additional
process RSS; it is not an OS-enforced memory cap. Model mappings, runtime
allocations, and operating-system file cache can exceed the selected value.
Automatic layer pinning and automatic GPU offload are not implemented.

## Run the local chat UI

Install the listed Python packages and start the local server:

```powershell
python -m pip install -r requirements.txt
python pshe_studio.py --host 127.0.0.1 --port 8765
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765). Enter a Safetensors model
folder/index/file or a GGUF file/directory, then choose **Initialize model**.
Initialization builds the disk-backed tensor index. Safetensors inference
starts when the first chat message is sent. GGUF generation is provided by
`llama-cpp-python` when installed; it uses the upstream llama.cpp runtime.
The hardware panel's RAM value configures a cooperative memory circuit breaker
and tunes GGUF context length; it is not an OS-enforced cap. The server binds
to localhost.

For the BLOOM checkpoint used in the measurements:

```powershell
python run_pshe.py `
  --model_path "C:\path\to\bloom-560m" `
  --prompt "السلام عليكم ورحمة الله" `
  --new-tokens 32
```

## GGUF generation and inspection

The GGUF reader uses the official `gguf` Python package to memory-map files,
resolve a complete numbered shard set, report per-tensor GGML types and byte
ranges, index those ranges in SQLite, and dequantize selected tensors in
bounded chunks. For example:

```powershell
python gguf_surgical_loader.py "C:\models\model.gguf" --tensor "blk.0.attn_q.weight"
```

**GGUF generation smoke test:** the real 19,077,344-byte
[`stories15M-q4_0.gguf`](https://huggingface.co/ggml-org/models-moved/resolve/main/tinyllamas/stories15M-q4_0.gguf)
was loaded through llama.cpp via the Studio API. One measured run produced
`"What is this?" Mom: "I'm going to the zoo..."` with 0.291 GB peak RSS,
225.18 tokens/s, and 39.6 µs tree lookup. The result is a smoke test of that
fixture only; it does not validate all GGUF architectures, quantizations, or
large-model memory use.

The GGUF reader separately indexes tensor byte ranges and dequantizes supported
tensors in bounded chunks. A real Llama GGUF fixture contained 57 tensors and
24,407,712 indexed weight elements; a Q4_0 embedding tensor decoded to
9,216,000 finite values. This parser path is not a second inference engine.

## Components and weight formats

- `pshe_studio.py`: single-file standard-library HTTP server and bilingual UI.
- `pshe_unified.py` / `run_pshe.py`: index, route, and invoke inference.
- `tree_cell_index.py`: SQLite hierarchy and disk-backed stress benchmark.
- `exact_streamer.py`: meta initialization, mmap tensor hooks, and exact
  checkpoint-precision inference for validated architectures.
- `async_prefetcher.py`: bounded asynchronous reads for the next transformer
  layer's Safetensors ranges, limited to 64 MiB per layer and disabled at high
  system-memory pressure. This warms the OS file cache; it is not expert
  routing or a guaranteed speedup.
- `gguf_surgical_loader.py`: GGUF metadata/shard reader, mmap tensor offsets,
  and bounded dequantization for supported GGML tensor types.
- `hardware_profiler.py`: device information and advisory memory-budget modes.
- `stability_guardian.py`: process priority, RAM circuit breaker, layer watchdog,
  and conditional I/O pacing.
- `gguf_chat_worker.py`: disposable GGUF inference process with a response
  watchdog and per-request model cleanup.
- `stress_filter_benchmark.py`: live API cooldown, RSS-tolerance, responsiveness,
  and attribution-tamper tests.
- `integrity_guard.py`, `AUTHORS.md`, `LICENSE`: attribution check and MIT
  licensing; the check detects missing/changed notices but is not tamper-proof.
- `real_model_adapter.py`: Safetensors adapter and GGUF loader wrapper.

For a sharded model, point `run_pshe.py --model_path` at the directory
containing `model.safetensors.index.json`, or at that index file directly. The
index maps parameter names to shard filenames; tensor offsets are read from
each shard's Safetensors header. The Studio can index these shards, but
architecture/model execution must still be validated before relying on it.

---

# English

**Founded & Engineered by Mohammed Hussam Al-Azzam (محمد حسام العزام) & Team**

PSHE is an experimental disk-backed inference prototype. The direct loader
constructs selected Hugging Face model structures on PyTorch's `meta` device,
maps Safetensors ranges by indexed byte offsets, executes a module, and releases
its parameters back to `meta`. Embeddings and the output projection are read in
rows/chunks. The SQLite B-tree stores tensor/shard addresses; it is not a
semantic knowledge base and cannot answer questions from inactive weights.

> **Scope:** BLOOM-560M is the only end-to-end architecture tested in this
> workspace. Llama, Qwen2/Qwen2-MoE, and Mistral are recognized but not yet
> validated. Standard Safetensors shard-index discovery/indexing is implemented,
> but multi-shard inference has not been verified. GGUF files and numbered
> shards can be inspected, indexed, and dequantized in bounded chunks for
> F16/BF16/F32, Q4_0, Q4_K, Q5_K, Q6_K, Q8_0, and IQ4_XS. Optional GGUF
> generation uses upstream `llama-cpp-python`, not a PSHE-native executor;
> active-expert MoE routing is not instrumented. Q4_K_M is a mixed quantization
> preset, not a tensor type. No 400B–600B checkpoint has been tested or
> certified; mmap does not guarantee a 1.5GB memory ceiling.

## Measured results

| Test | Result |
|---|---:|
| BLOOM reference-vs-direct-mmap final-logit cosine | 0.999899 |
| Direct-mmap Peak RSS, 32 generated tokens (measured run) | 0.853 GB |
| Studio chat API Peak RSS (4-token run after repetition fix) | 0.852 GB |
| Direct-mmap generation speed, 32-token run | 1.93 tokens/s |
| Studio chat API generation speed (4-token run after repetition fix) | 0.789 tokens/s |
| Studio chat API tree lookup (4-token run after repetition fix) | 5.8 µs |
| Server process RSS after request cleanup | 0.206 GB |
| Real-checkpoint tree lookup | approximately 5.8–13.5 µs |
| Synthetic tree stress | 10,000,001 nodes (10M leaves) |
| Synthetic tree build / database size | 8.86 s / 132.15 MB |
| 10M-node synthetic index lookup / Peak RSS | 41.9 µs / 46.3 MB |

The updated Studio chat run generated `Hi, I am` without the previous repeated
greeting. It used 0.852 GB Peak RSS and 0.789 tokens/s for a 4-token request.
The server process returned to 0.206 GB RSS after immediate request cleanup.
These measurements do not generalize to other models or longer generation
runs.

## 400B Turbo Sparse Mode (experimental)

The opt-in `--turbo-sparse` path measures hidden-state cosine delta in the
middle half of Transformer layers and skips the following layer when delta is
below `0.015`. For MLP output projections (`down_proj` and BLOOM's equivalent),
it selects the top 35% input columns by mean activation magnitude across the
current tokens, then reads/computes those columns in bounded mmap chunks. The
Studio toggle is enabled only for Safetensors models.

This is an approximation that can change logits and generated text, and it can
be slower on smaller models. A local BLOOM-560M smoke run with a forced `1.0`
threshold skipped 18 layer calls across three forward passes and used about
35% of MLP columns; it generated two tokens at 0.39 tokens/s with 0.687 GB Peak
RSS. This verifies execution only, not a speedup or 400B performance.

## Cooldown, stability, and request cleanup

`/api/chat` rejects overlapping requests and requests made during the
**20-second post-response cooldown** with HTTP `429`, a `remaining_seconds`
JSON field, and a `Retry-After` header. The bilingual UI shows a live countdown.
Safetensors and GGUF inference run in disposable child processes with a
300-second response timeout; temporary inference reports are removed after
reading.

`stability_guardian.py` permits inference until available system RAM reaches
the 200 MiB reserve, or the user's separate additional-process-RSS budget is
exceeded, after a garbage-collection attempt; a lower process budget can stop
inference before the reserve is reached. It lowers process priority,
attempts to reserve one CPU core, and checks a 300-second per-layer watchdog
on the Safetensors path. These are best-effort safeguards, not guarantees
against OOM or a frozen native library call.

After a response, the browser removes the user prompt from the DOM and request
history; the server clears parsed request data and deletes temporary reports,
then calls `gc.collect()`. The current assistant answer remains visible until
the next prompt. Securely zeroing every physical RAM copy cannot be guaranteed:
Python, native runtimes, allocators, and the OS may retain released pages.
`stress_filter_benchmark.py` checks RSS against a configurable tolerance and
tests the live cooldown, API responsiveness, and attribution guard; this is
not proof of mathematically zero memory leakage.

```powershell
python stress_filter_benchmark.py --base-url http://127.0.0.1:8765
```

## Start PSHE Studio

```powershell
python pshe_studio.py --host 127.0.0.1 --port 8765
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765), enter a local Safetensors
model folder/index/file or a GGUF file/directory, and select **Initialize
model**. Safetensors inference starts on the first chat message for supported
architectures. Install the optional backend into the launcher's environment with
`.venv\Scripts\python.exe -m pip install -r requirements-gguf.txt` to generate
with GGUF models.
The bilingual UI reports weight format and indexed parameter count; active
parameters are not measured. The selected RAM budget is a cooperative circuit
breaker for additional process RSS, not an OS-enforced cap. The server binds to
localhost only.

For sharded checkpoints, pass the model directory containing
`model.safetensors.index.json` or the index file itself. Its weight map is used
to discover shard filenames; each shard header provides the tensor byte ranges.
Indexing support is implemented, but inference still requires architecture and
model-specific validation.

### GGUF reader and generation

```powershell
python gguf_surgical_loader.py "C:\models\model.gguf" --tensor "blk.0.attn_q.weight"
```

The reader uses `gguf` to inspect metadata and yield bounded dequantized chunks.
Generation, when enabled, is handled by the optional `llama-cpp-python`
dependency using llama.cpp's mmap loader. Neither path proves that a
400B–600B model fits within 1.5GB RAM. Active-expert routing is not implemented.
Supported reader tensor types are F16/BF16/F32, Q4_0, Q4_K, Q5_K, Q6_K, Q8_0,
and IQ4_XS. Q4_K_M is a mixed quantization preset whose tensors use underlying
GGML types such as Q4_K.

A real-file reader smoke test used the 19,077,344-byte
[`stories15M-q4_0.gguf`](https://huggingface.co/ggml-org/models-moved/resolve/main/tinyllamas/stories15M-q4_0.gguf)
Llama fixture: 57 tensors and 24,407,712 indexed weight elements. The
Q4_0 `token_embd.weight` tensor was decoded into 9,216,000 finite values in
bounded chunks. This verifies file parsing and dequantization, not generation
or every quantization type on a production model.
