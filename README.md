# Flyweight

Flyweight serves GGUF and safetensors language models from a native C++/CUDA
runtime, behind OpenAI- and Anthropic-compatible HTTP APIs and a bundled chat
UI. It is built for one NVIDIA card (AMD RDNA cards run too, experimentally,
through ROCm) and a lot of host RAM: mixture-of-experts
checkpoints larger than VRAM run with their routed experts on the CPU, or
split between the two, and the runtime measures what fits rather than asking.

**[Flyweight Desktop](#desktop-app)** puts all of it in an app for Windows and
Linux: pick or download a model, press Start and chat, with every engine
option, a live monitor and benchmarks a click away. No terminal, Python or CUDA
toolkit needed. **[Download it](#the-easy-way-download-the-app)**, or run
`flyweight app` from a pip install.

![Flyweight Desktop: the best model for this computer, an example answer at the speed to expect, how long everyday things take, and the other models from lighter to smarter](https://raw.githubusercontent.com/yairpatch/flyweight/main/docs/images/desktop-home.png)

| Family | Formats | Highlights |
| --- | --- | --- |
| Qwen 3 / 3.5 / 3.6 / 3.8, dense and MoE | GGUF; safetensors (3.5 family) | Full feature set: multi-token prediction, expert offload, image input via `mmproj` |
| Qwen4-35B-A3B, Qwen3.8-Flash-Next (`qwen4exp`) | GGUF | Hybrid DeltaNet + gated attention; image input; MTP with a draft block or `--mtp-model` |
| DeepSeek-V4 / V4-Flash | GGUF | Its own CPU/hybrid runtime; DSpark speculative drafts via `--mtp-model`; DSML tool calls |
| BailingMoE3 (Ling 3.0) | GGUF; safetensors | Its own runtime with per-slot snapshot prefix reuse |
| K2-Horizon (dense, MoVA) | GGUF | Grouped norms, softplus attention gate; the MoVA value experts page through their own cache |
| Gemma 4 | GGUF | Routed experts must be Q4_0 (the QAT release); no MTP |
| Laguna 2.1 | GGUF | Per-head attention gate; no MTP |
| Muse Glimmer | GGUF | Channel-tagged reasoning; native ATEM tool calls; no speculative decoding |
| LFM2 / LFM2-MoE (LFM2.5) | GGUF | Gated short-conv + GQA hybrid; native pythonic tool calls; no speculative decoding |
| Nemotron 3.5 Bolt (`nemotron_h_moe`) | GGUF | Mamba-2 + GQA + latent-MoE hybrid; routed experts on the CPU; no speculative decoding |
| Inkling 2 Mini (`inkling2`) | GGUF | Loopable MoE transformer with SiTU experts, relative-position attention and short convolutions. Runs on its own CPU runtime; prefill is one token at a time |
| Mistral 5 Nano "NemoChonk" (`mistral5`, `nemochonk`) | GGUF; Mistral's own checkpoint folder | Gated DeltaNet + sparse attention + latent-MoE hybrid on its own runtime, with a GPU cache for routed experts. Loads the published MXFP4 weights without converting them. The GPU caches MXFP4, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS and IQ2_XXS experts, in any mix; a layer with experts of any other type runs them on the CPU. Native reasoning and tool calls; image input on the GPU (the tower from Mistral's folder, `--mmproj` for a GGUF); no speculative decoding yet |
| Nemotron-Labs Dory 2.0 (`dory2`) | GGUF | Gated DeltaNet + attention hybrid whose middle layers run 1 to 4 times per token, on its own runtime; `--loops N` picks how often (default: the file's count, 4). Wholly on the GPU or wholly on the CPU. Native reasoning and tool calls; no speculative decoding |

Image generation with [Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo)
or [Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) (RGBA out)
runs on the same engine beside a chat model (`--image-model`).

## Install

### The easy way: download the app

No terminal, no Python, no CUDA toolkit.

| | Download | Then |
| --- | --- | --- |
| **Windows 10/11** | [Flyweight-Setup-windows-x86_64.exe](https://github.com/yairpatch/flyweight/releases/latest/download/Flyweight-Setup-windows-x86_64.exe) | Open it and click through. No administrator rights needed. Flyweight lands in the Start menu (and on the desktop). |
| **Linux** (x86-64) | [Flyweight-linux-x86_64.AppImage](https://github.com/yairpatch/flyweight/releases/latest/download/Flyweight-linux-x86_64.AppImage) | Double-click it. If your file manager only offers to open it as a file, right-click → *Properties* → *Allow executing as a program* first. It adds itself to your applications menu. |

If a link answers 404, the newest release does not carry the app yet. The
latest builds are then on the newest successful
[Desktop workflow run](https://github.com/yairpatch/flyweight/actions/workflows/desktop.yml):
sign in to GitHub, open the run, and download from *Artifacts* (each is a zip
holding the installer or the AppImage).

No model yet? **Get a model** in the app recommends ones that fit this
computer's memory and graphics card, downloads the right file from Hugging
Face (resumable, checksum-verified) and selects it, so the next step is
pressing Start.

The first launch checks the computer. With an NVIDIA card, the app offers
**Set up GPU**: one click downloads NVIDIA's runtime compiler and headers
(about 95 MB, once) into Flyweight's own folder, so the CUDA toolkit is never
needed. If the card's driver is missing, it says so and links to NVIDIA's
download page. Without an NVIDIA GPU, models run on the CPU.

The installer is not code-signed yet, so Windows may show *"Windows protected
your PC"*: click **More info**, then **Run anyway**. Uninstall from
*Settings → Apps* like any other program.

When a new version is out, **Update to …** appears at the bottom of the app's
menu. It downloads in the background and is checked against the SHA-256 GitHub
lists for it; then **Restart to update** closes the app, installs the new
version and opens it again. Chats, settings and models stay. Versions before
0.56.0 do not have this: download the app once more from the table above. An
AppImage needs to be in a folder you can write to; otherwise the button opens
the release page.

### With pip (developers and servers)

Wheels are on PyPI as `flyweight-llm` for Linux x86-64 (manylinux 2.28) and
Windows x64. The import package and the command are `flyweight`:

~~~bash
python -m venv .venv && source .venv/bin/activate   # .venv\Scripts\Activate.ps1 on Windows
pip install flyweight-llm
flyweight doctor
flyweight app        # the desktop app (see "Desktop app" below)
~~~

`doctor` reports whether this machine can serve and names the fix for
anything missing. Only `FAIL` lines block; a missing GPU is a warning, since
`--backend cpu` serves without one.

### GPU requirements

Nothing CUDA is linked into the wheel. At startup the runtime loads the
NVIDIA driver and NVRTC, compiles its kernels for your card, and reads the
CUDA headers (`cuda_fp16.h`, CCCL) from `CUDA_PATH`, `CUDA_HOME`,
`/opt/cuda` or `/usr/local/cuda`. So you need:

- the proprietary NVIDIA driver (`nvidia-smi` shows a device),
- the CUDA toolkit for NVRTC and the headers: the `cuda` package on Arch,
  `cuda-toolkit` on Debian, Ubuntu and Fedora, or NVIDIA's installer. `nvcc`
  is never used.

cuBLAS is optional and used when present. Any compute capability runs; int8
tensor-core kernels need 7.5 or newer, and the NVFP4 prefill path needs
Blackwell. CUDA 13 cannot compile for Maxwell, Pascal or Volta, so GPU setup
installs the CUDA 12 compiler on those cards even when the driver reports
CUDA 13.

### AMD GPUs (experimental)

`--backend rocm` runs the same kernels on AMD RDNA GPUs (Radeon RX 6000, 7000
and 9000, and RDNA APUs) through HIP, Linux only. `auto` tries it after CUDA.
Nothing ROCm is linked into the wheel either: the runtime loads `libamdhip64`
and `libhiprtc` from the loader path or `ROCM_PATH` (default `/opt/rocm`),
and hipRTC compiles the kernels at startup (about 30 s, cached on disk by
ROCm afterwards). You need the HIP runtime -- `hip-runtime-amd` on Arch, or
AMD's ROCm packages elsewhere -- and your user in the `render` group.
`flyweight doctor` reports what it finds.

What to expect: output agrees with the CUDA path (greedy tokens can differ at
near-ties, as between any two GPUs). On RDNA3 (Radeon RX 7000) the prompt's
quantized projections run on the WMMA matrix cores, about twice the prompt
throughput of the dot-product kernels on a Qwen3.5-4B Q4_K_M (RX 7600);
`FLYWEIGHT_WMMA=0` turns them off. RDNA2 has no matrix cores and RDNA4's are
not used yet, and prompt attention runs on scalar kernels everywhere, so
prompt processing is still below what the card can do. CDNA (Instinct) cards are refused: the kernels
assume a 32-lane warp, and CDNA only runs 64-lane wavefronts. An APU ROCm does
not list may need `HSA_OVERRIDE_GFX_VERSION` (10.3.0 for RDNA2, 11.0.0 for
RDNA3).

Unsupported APUs can be unreliable. On a Radeon 610M (gfx1036) with ROCm 7.2,
the driver occasionally drops a kernel launch or runs a kernel ahead of the
copy queued before it. A plain HIP loop shows this with Flyweight not
involved. Mixture-of-experts models, whose CPU expert path churns host memory,
then decode garbage in a fraction of runs. Treat output from a GPU ROCm does
not list as untrusted. A discrete RDNA2/3/4 card, or an APU on ROCm's support
list, is what this backend targets.

### From source

Needed on macOS, on ARM, and for developing Flyweight. Python 3.11+, CMake
3.24+, and a C++20 compiler: GCC 13+ or Clang 16+ on Linux, MSVC v143 (any
Visual Studio 2022 edition or the Build Tools) on Windows. Ninja is optional
but makes the Windows build parallel.

~~~bash
git clone https://github.com/yairpatch/flyweight
cd flyweight
pip install .            # compiles the runtime; a few minutes
flyweight doctor
~~~

If `pip install` fails on the compiler, `PYTHONPATH=src python -m flyweight
doctor` from the checkout says which of CMake, the compiler and the build
tool it cannot see. If the `flyweight` command is not on PATH, `python -m
flyweight` takes the same arguments.

## Quick start

From a terminal, `flyweight app` opens the [desktop app](#desktop-app). To
serve without it:

~~~bash
flyweight serve model.gguf
~~~

Open `http://127.0.0.1:8000/` for the chat UI, or call the API:

~~~bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "local", "messages": [{"role": "user", "content": "Say hi."}], "max_tokens": 64}'
~~~

`MODEL` is a `.gguf` file (the first shard of a split archive) or a
safetensors checkpoint directory. The defaults choose the backend and memory
layout from what the machine has; the flags below are the ones worth
knowing. `flyweight serve --help` lists everything, grouped.

## Desktop app

Prefer a window to a terminal? Flyweight Desktop runs on Linux and Windows:

~~~bash
flyweight app                      # open it
flyweight app --install-shortcut   # add it to the applications / Start menu
~~~

The first page answers one question: which model should this computer run? It
picks the best one and says what to expect from it here: an example answer
written at the speed it should reply at, how long a quick question, a hard one
and a page of text take, what it is good and weak at, and whether other apps
still have room while it runs. The other models are one click away, from the
lightest to the smartest, and one button downloads the model, starts it and
opens the chat. Models already on disk are
found and start right away.

The speed is an estimate from the measured bandwidth of the card and of system
memory. After a model's first longer reply the app shows the speed it really
ran at, marked "measured here". Times that include thinking assume a typical
amount of it, so they are a guide.

From then on the app opens on an empty **chat**. The first message starts the
model. Its name at the top switches to another one, *New chat* (or
Ctrl+N) starts over, *Chats* holds earlier conversations, which stay on this
computer, and *Options* asks a few plain
questions: how much the model should remember, whether it thinks before it
answers, how answers should sound, and whether to leave room on the graphics
card for other apps. *Compare the choices* says what each answer means. Answers
are saved per model. The ones that need a restart
say so, with a button for it.

**Use it in another app** shows the address and model name to paste into a
coding tool, and a ready `opencode.json`.

**Power user mode**, a switch in Options, adds *Advanced*:

- **Options**: every `flyweight serve` option. Start from a goal, such as
  *Get faster replies* or *It does not fit or does not start*, and see only the
  options that help, or browse the groups. Each option has a plain name and
  opens to say what it gives, what it costs, when to change it, whether it needs
  a restart, and its flag. Rarely needed ones are one click further, and those
  that do nothing for this model or computer are set aside with the reason.
  *Your changes* lists what is no longer normal, each with an undo. The command
  can be copied, a `flyweight serve ...` line can be pasted to take its options
  over, and one set of options can be the default for new models. The list
  comes from the CLI's own definitions, so a new option shows up even before it
  has a plain name.
- **Live**: tokens a second, time to the first word, prompt speed, graphics card
  and system memory, the engine's caches, and a table of recent replies.
- **Tools**: get the most out of the model (`tune --advise`, below), a speed test (`benchmark`), what
  lands on the card and in memory (`plan`), the model's details (`inspect`),
  `generate`, `imatrix` and `transcript-audit`, plus the chat's reply settings,
  functions, raw requests and tokenizer.
- **Log**: the engine's output and every command the app ran.

*Make it faster* in Options asks what the model is used for, tries settings on
this computer for about 5 or 20 minutes, and sorts what helped in two: gains
that leave answers as exact as they were, which are switched on, and gains that
cost something (exactness, memory of the conversation, thinking time), which
stay off and say what is given up. The chosen set is timed together with a long
text before it is saved, and *Undo* brings the old settings back. It says when
another program is using the graphics card, and stops if one starts, or the
computer is unplugged, during the test, because the numbers could no longer be
compared.

*Check my computer* in Options runs `flyweight doctor`, with copyable fixes, GPU
setup and the app-menu shortcut.

The app also handles the usual first-run problems:

- **Checks the computer first.** The first launch runs `flyweight doctor`;
  each problem comes with its fix and a copy button.
- **Catches the wrong file.** Picking the vision projector (`mmproj-*.gguf`),
  part 2 of a split GGUF, the folder around a single GGUF, a half-downloaded
  file or a file inside a safetensors folder is either corrected or explained.
  A projector found beside the model is offered as image input, and a Qwen4
  model downloaded without its n-gram table uses one found beside it.
- **No port clashes.** A busy port is skipped for the next free one.
- **Failures in words.** When the engine stops, a one-line diagnosis names the
  fix: out of memory, port taken, CUDA toolkit missing, damaged file.
- **Gets you a model.** *All models* measures memory, GPU and disk, then
  lists recommended models with a plain verdict for each ("Runs fast on your
  GPU", "Runs well (GPU + memory)", "Too big for this computer") and a
  *Best match*. Downloads pause and resume, are verified against Hugging
  Face's SHA-256 and land in `~/Flyweight Models` (changeable). A search box finds any GGUF on Hugging Face and marks
  architectures Flyweight cannot run. The recommended list is
  `src/flyweight/model_catalog.json`; the app reads it from the main branch,
  so edits reach installed apps without a release. `HF_ENDPOINT` points at a
  mirror and `HF_TOKEN` is sent when set.
- **Sets up the GPU.** An NVIDIA card with only the driver installed gets
  NVRTC and the CUDA headers in one click; a missing driver is pointed out
  with a link to it.
- **Remembers** your settings and recent models, updates itself when you say
  so (a pip install is shown the command to run instead), and stops the model
  when the window closes.

The interface is a local React app (`web/src/desktop/`, built into
`src/flyweight/desktop_ui/` by `pnpm build`) in its own window. With `pip install
"flyweight-llm[desktop]"` it uses a native webview (WebView2 on Windows).
Without it, Flyweight opens the page as an app window of Edge, Chrome,
Chromium or Brave (Edge ships with Windows), and as a last resort in a
browser tab (`--window` picks one). File dialogs are the system's own:
Windows' picker, zenity or kdialog on Linux. The engine is the ordinary
`flyweight serve`, run as a child process, so everything in this README
applies to it.

The downloads at the top of this README are this app, frozen with its own
Python. `python tools/build_desktop.py --installer` builds them from an
installed wheel: the Inno Setup installer on Windows and the AppImage on Linux
(`packaging/` holds the installer script and icons). On each release,
`.github/workflows/desktop.yml` builds both from the released wheels and
attaches them to the release page.

From a pip install, `python -m flyweight.gpu_setup install` does what the
app's **Set up GPU** button does, and `flyweight serve` uses the result.

## Serving

### Context and memory

| Flag | Default | Meaning |
| --- | --- | --- |
| `--context N` | 32768 | prompt plus output tokens per sequence |
| `--max-tokens N` | 4096 | output cap for requests that do not set one |
| `--parallel N` | 1 | independent sequence slots, each with its own KV cache |
| `--scratch-context N` | 0 | smaller context for the slots past the first |
| `--cache auto\|off\|MIB` | auto | host-RAM cache for displaced conversations, restored by longest prefix. `auto` is one eighth of free RAM, capped at 8 GiB |
| `--cache-dir DIR` | off | keep that cache on disk across restarts: saved at shutdown (Ctrl-C or SIGTERM), restored at startup within the `--cache` budget. Each model and configuration gets its own subdirectory, and the three most recent are kept |
| `--cache-type-k`, `--cache-type-v` | f16 | KV precision: `f32`, `f16`, `bf16`, `q8_0`, `turbo3`, `turbo4` |
| `--loops N` | 0 | Dory 2.0 only: how many times its recurrent layers run per token, 1 to 4. More loops answer better and cost more time and KV memory; NVIDIA suggests 2 for everyday use. 0 takes the checkpoint's own count |
| `--gpu-cache-mib N` | 0 | VRAM for the expert cache; 0 sizes it from what is free at startup |
| `--expert-mode` | auto | where routed experts run, below |
| `-ngl N\|auto\|all` | auto | layers kept on the GPU, as llama.cpp's `-ngl`: a dense model's FFN blocks, or a MoE model's whole expert layers (the rest run on the CPU). Attention and KV stay on the GPU |
| `--cpu-threads N` | 0 | CPU expert workers; 0 picks the physical cores |
| `--dense-requant auto\|q8\|off` | off | optionally repack BF16 dense weights to Q8_0 on the GPU; `auto` uses VRAM pressure and `q8` forces conversion |
| `--mtp-drafts N` | 0 | speculative decode with the checkpoint's draft block, up to 8 |
| `--mtp-model PATH` | | a standalone draft GGUF (Qwen MTP files, DSpark for DeepSeek-V4, Mistral 5's) |
| `--ple PATH` | | a Qwen4 n-gram (PLE / Engram) table from its own file: a table-only GGUF, or another quant's last shard. Use it when the model's own table shard is absent or you want a different table precision |
| `--backend auto\|cuda\|rocm\|cpu` | auto | `rocm` runs on an AMD RDNA GPU; `cpu` runs every kernel on the host |

Expert modes:

| Mode | Prompt experts | Decode experts | Use |
| --- | --- | --- | --- |
| `auto` | CPU | hot set on the GPU, misses on the CPU | default |
| `cpu` | CPU | CPU | least VRAM |
| `resident` | GPU | GPU | refuses to start unless every expert fits |

The older `hybrid`, `gpu`, `legacy-hybrid` and `legacy-paging` values are
accepted as aliases. On `--backend cpu` the mode is forced to `cpu`.

Prompt caching is automatic and needs no flag: a conversation that leaves
the GPU is packed into the host cache and restored on its next request, and
mid-prompt checkpoints (`--prefill-checkpoint-interval`, default 256 tokens)
let a conversation that diverged part-way reuse the part it shares.

### Choosing KV precision

`q8_0` halves the KV cache and `turbo4` quarters it. That matters most on a
dense model with a wide `head_dim`, where KV competes with the weights for
VRAM and every dense block that loses is re-read over PCIe on each token.
Qwen3.8-27B (UD-IQ2_XXS) on a 12 GB card:

| context | KV | dense blocks spilled | decode |
| --- | --- | --- | --- |
| 16K | `f16` | 5 of 64 | 16.6 tok/s |
| 16K | `q8_0` | none | 23.2 tok/s |
| 32K | `f16` | 16 of 64 | 10.8 tok/s |
| 32K | `q8_0` | 5 of 64 | 15.3 tok/s |
| 32K | `turbo4` | none | 22.9 tok/s |

If the startup banner reports dense blocks on the CPU, spend KV precision to
buy them back before anything else. `auto` only reaches for `turbo4` on a
MoE checkpoint above 32K context.

### Public deployment

~~~bash
FLYWEIGHT_API_KEY="$KEY" flyweight serve model.gguf --host 0.0.0.0 \
  --concurrency 8 --max-connections 64 --cors-origin https://app.example
~~~

- `FLYWEIGHT_API_KEY` (or `--api-key`, which other users of the machine can
  see in the process list) requires `Authorization: Bearer` or
  `x-api-key` on every route except the UI's static files. No key means no
  authentication.
- `--cors-origin` names the web page that may call the server from a browser.
  Without it, that is the server's own UI and pages opened on the same
  computer; any other page gets HTTP 403. `*` allows every page. Clients that
  are not browsers are unaffected.
- `--image-urls` sets which `http(s)` image URLs the server fetches for a
  request: those on public addresses (`public`, the default), any, your own
  network included (`allow`), or none (`deny`).
- `--concurrency` (default 64) bounds requests admitted to inference; the
  rest get HTTP 429 with `Retry-After`. `--max-connections` (default 128)
  bounds HTTP threads, `--request-timeout-seconds` (default 30) the time a
  client may take to send its body.
- `--strict-model` rejects requests naming a model other than `--model-name`.
- Request bodies are capped at 64 MiB.

### The server log

One row per request:

~~~
          endpoint   prompt  cached   ttft     out   tok/s  finish        total
10:49:45  chat        26.5k     98%   1.7s     112    35.8  tool call      4.9s
11:30:01  chat           --      --     --      --      --  400         0.1s  prompt is too long: 70212 tokens > 65536 maximum
~~~

`prompt` is the rendered prompt length, `cached` how much of it the prefix
cache served, `ttft` the wait before the first token, `finish` why generation
stopped. A low `cached` on a conversation that only appended is what a cache
problem looks like. `--quiet` prints failures only; `--verbose` adds the
access log and the prefix-cache diagnostics. Colour is off when redirected
or under `NO_COLOR`.

### Chat UI

The single-page app at `/` reaches everything the server exposes: chat over
any of the three protocols with a collapsible thinking panel and an **Answer
now** button, tool definitions with cards to paste results into, image
attachments when a vision tower is loaded, PDF, Word, Excel and text
attachments always (extracted in the browser, never uploaded as files), a
settings panel for every sampling and reasoning knob, a runtime dashboard
over `/health`, a tokenizer view, a raw-completions playground, an image
studio when `--image-model` is set, and an inspector that keeps each
request's body, SSE frames and an equivalent `curl` line. Conversations live
in the browser's IndexedDB; the API key lives in session storage.

### Codex CLI

Codex CLI can use Flyweight as a custom provider through its Responses API.
Start Flyweight with an API key if you want the local endpoint authenticated:

~~~bash
FLYWEIGHT_API_KEY=local-dev-key flyweight serve model.gguf
~~~

Add a provider to `~/.codex/config.toml`:

~~~toml
model_provider = "flyweight"
model = "local"
model_reasoning_effort = "medium"

[model_providers.flyweight]
name = "Flyweight"
base_url = "http://127.0.0.1:8000/v1"
wire_api = "responses"
env_key = "OPENAI_API_KEY"
~~~

Set `OPENAI_API_KEY=local-dev-key` in the shell that launches Codex when the
server uses `FLYWEIGHT_API_KEY`. If the server has no API key configured,
`env_key` can be omitted. Use the model name reported by `GET /v1/models` if
you enabled `--strict-model`.

Codex may include built-in Responses tools such as hosted web search in its
request. Flyweight ignores non-function tool entries; function tools are
passed through to the model and returned for Codex to execute.

## API

| Route | Protocol |
| --- | --- |
| `POST /v1/chat/completions`, `POST /v1/completions` | OpenAI |
| `POST /v1/responses`, `GET`/`DELETE /v1/responses/{id}`, `POST /v1/responses/input_tokens` | OpenAI Responses; the 128 most recent are kept, `store: false` skips one |
| `GET /v1/models`, `GET /v1/models/{id}`, `GET /v1/me` | OpenAI |
| `POST /v1/messages`, `POST /v1/messages/count_tokens` | Anthropic |
| `POST /v1/images/generations`, `/v1/images/edits` | OpenAI Images, with `--image-model` (edits: Qwen-Image-2.1) |
| `POST /v1/chat/completions/{id}/stop_thinking`, `POST /v1/messages/{id}/stop_thinking` | Flyweight |
| `GET /health`, `GET /props`, `GET /slots`, `POST /tokenize`, `POST /detokenize` | llama.cpp-style |

Every generation route streams over SSE with `"stream": true`; chat streams
honour `stream_options.include_usage`. `usage` reports `cached_tokens` (the
prompt prefix reused) and `reasoning_tokens`. `logprobs`, `logit_bias` and
`n` other than 1 are rejected with 400 rather than ignored.

Chat requests render through the checkpoint's own `chat_template`. Sampling
defaults come from a `generation_config.json` beside the model, else from the
settings inside the GGUF (`general.sampling.*`), else they are llama.cpp's
(temperature 0.8, `top_k` 40, `top_p` 0.95, `min_p` 0.05, penalties off). A
model that brings its own and names no `min_p` runs without one. Precedence is
request, then server flag, then the model's, then built-in. `GET /props` reports the
resolved defaults, the reasoning-effort levels the template accepts, and a
`capabilities` list.

### Thinking

- `reasoning_effort` (`low`, `medium`, `high`, `xhigh`, or `none` for off)
  is read from the flat field, `reasoningEffort`, Responses-style
  `reasoning.effort`, `chat_template_kwargs.reasoning_effort`, and Anthropic
  `output_config.effort`, so Claude Code, opencode and pi all work unchanged.
  A level the template does not name maps to its nearest neighbour.
  `--reasoning-effort` sets the server default; `none` there means the server
  does not reason unless a request asks.
- `reasoning_budget_tokens` is a hard ceiling: at the limit the sampler
  closes the thinking block and the answer resumes. Anthropic's `thinking:
  {"type": "enabled", "budget_tokens": N}` maps onto it, and a `/v1/messages`
  request that thinks without a budget gets half its `max_tokens` or 2048,
  whichever is smaller. `--thinking-budget N` applies one cap everywhere; 0
  removes it.
- A thought that keeps announcing its next step without taking it ("OK, making
  the call now", over and over) is closed so that the model acts on it. The
  server's log says when. `FLYWEIGHT_THINKING_LOOP_GUARD=0` turns this off.
- The `stop_thinking` routes interrupt a live stream's thinking on the next
  token. `{id}` is the id from the stream's first event.
- `prefill_progress: true` on a streaming request adds `ping` frames with
  `flyweight.prefill` progress while a long prompt is evaluated.

Chain-of-thought arrives in `reasoning_content` on OpenAI routes and as
`thinking` blocks on `/v1/messages`, never in `content`.

### Tools and structured output

Declared tools are enforced by a sampler grammar: the name must be declared,
required parameters present, array and object values well-formed JSON.
`response_format` (`json_object`, `json_schema`; `text.format` on
`/v1/responses`) is enforced the same way. Tool-call arguments stream
incrementally where the format supports it. DeepSeek-V4, BailingMoE3 and
K2-Horizon render tools through their own templates and are parsed but not
grammar-enforced; Muse Glimmer uses its native ATEM format and supports one
tool call per turn. LFM2 writes its calls as a Python-style list between
`<|tool_call_start|>` and `<|tool_call_end|>`; they are parsed, not
grammar-enforced. Other families get the Hermes-style tool prompt and
grammar.
`parallel_tool_calls: false` caps a turn at one call, and
`--max-tool-call-tokens` bounds a runaway one.

Inside a tool call, repetition penalties pause and temperature is capped at
0.2, because an edit tool's arguments must reproduce file text exactly.

### Sampling

`temperature`, `top_k`, `top_p`, `min_p`, `repetition_penalty` (1 = off,
looks over the last `penalty_window` = 64 generated tokens),
`presence_penalty`, `frequency_penalty`, `seed`, `stop`. Each has a server
flag of the same name. A heavily quantized checkpoint that locks onto a line
usually wants `repetition_penalty: 1.1`; otherwise leave it off, since it also
penalizes quoted file content.

### Images in

Qwen 3.5-family and Qwen3.8-Flash-Next GGUFs accept images when their vision
tower is attached. The tower is the `mmproj-*.gguf` published beside the
model; decoding needs Pillow (`pip install 'flyweight-llm[vision]'`, included in
the desktop app):

~~~bash
flyweight serve Qwen3.5-35B-A3B-Q6_K.gguf --mmproj mmproj-Qwen3.5-35B-A3B-BF16.gguf
~~~

OpenAI `image_url`, Responses `input_image` and Anthropic `image` parts are
accepted, as `data:` or `http(s)` URLs (by default only those on public
addresses; `--image-urls allow` adds your own network and `deny` refuses them
all). Each image is resized to at most `--image-max-tokens` (default 1024,
one token per 32x32 block), counted as prompt tokens, and never re-encoded
when it sits inside a reused prefix. Without a tower an image part degrades
to a visible `[image omitted]` note rather than failing the request.

With Qwen3.8-Flash-Next and Qwen4-35B-A3B on a GPU that caches part of the
experts, the tower waits in host RAM and borrows expert cache slots only while
it reads a picture, so attaching it costs no VRAM; the first picture also builds
that copy, about the size of the `mmproj` (twice that for an F16 one).
Elsewhere the tower stays in VRAM, and the automatic memory budget leaves room
for it. `FLYWEIGHT_VISION_BORROW=0` keeps it in VRAM everywhere.

Mistral 5 reads its tower from Mistral's own checkpoint folder: served from
that folder it is there already, and a GGUF (none published so far carries the
tower) takes the folder as `--mmproj`. The tower runs on the GPU only, with
its weights streamed from the host; `--image-max-tokens` (one token per 28x28
block here) sizes the GPU memory it reserves at load, 563 MiB for the default
1024, and `0` leaves it out:

~~~bash
flyweight serve NemoChonk-Nano-95B-A7B-Preview-BF16-MXFP4-00001-of-00002.gguf \
    --mmproj NemoChonk-Nano-95B-A7B-Preview/
~~~

### Images out

`--image-model DIR` loads a diffusers snapshot of
[Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) or
[Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1)
(`text_encoder/`, `transformer/`, `vae/`, as `hf download` leaves it) and
serves it at `/v1/images/generations` and in the UI's image studio:

~~~bash
flyweight serve Qwen3.6-35B-A3B-Q6_K.gguf --image-model /path/to/Z-Image-Turbo
curl http://127.0.0.1:8000/v1/images/generations -H 'Content-Type: application/json' \
  -d '{"prompt": "a red bicycle leaning on a brick wall", "size": "1024x1024", "seed": 7}'
~~~

The request takes `prompt`, `size` (on the model's grid -- multiples of 16
for Z-Image, 32 for Qwen-Image-2.1 -- up to `--image-max-size`, which
defaults to the model's own maximum: 1024 and 2048), `n` (1 to
4), `seed`, `steps` (the model's own default: 8 for Z-Image, 40 for
Qwen-Image-2.1) and `shift` (0 lets Qwen-Image-2.1's shift follow the
image's size, as its pipeline does); the response is base64 PNG. Qwen-Image-2.1
renders RGBA: the PNG carries an alpha channel, and a prompt starting "This is
an RGBA image with transparency" is what makes the model use it. It also
edits: up to ten reference images go in as `images` (data URLs or base64) on
the same request, or as `image` parts of an OpenAI-shaped multipart
`POST /v1/images/edits`; the picture takes the last reference's shape unless
`size` is set, and the studio has an attach button for them. One render at a
time; a concurrent request gets
429. The encoder and DiT are quantized to Q8_0 on first open and cached
beside the checkpoint. The workspace starts sized for 1024x1024 and grows when a request needs
more; a render the card cannot fit fails on its own rather than at startup,
and `--image-reserve` holds the whole `--image-max-size` from the start
instead. `--image-weights` keeps them on the GPU (`device`) or
streams them from pinned RAM (`host`, about 1.7 GB of VRAM at 1024x1024);
`auto` picks `host` when they would take more than half the card, which is
what lets a 12 GB card serve a 35B chat model and Z-Image together.
`--image-precision balanced` (default) runs bf16 tensor-core GEMMs; `fast`
uses int8; `exact` keeps f32 activations at about eight times the time. A
1024x1024 render takes about 14 s on an RTX 5070 Ti laptop. Render at 1024:
the model is trained there.

Qwen-Image-2.1 also supports GGUF DiT checkpoints (e.g. from
[Abiray/Qwen-Image-2.1-GGUF](https://huggingface.co/Abiray/Qwen-Image-2.1-GGUF),
such as `qwen_image_2.1_Q6_K.gguf` or `Q4_K_M.gguf`). Use `--image-transformer PATH`
to point directly to the GGUF file alongside the snapshot:

~~~bash
flyweight serve Qwen3.8-27B-UD-IQ2_XXS.gguf \
  --image-model /path/to/Qwen-Image-2.1 \
  --image-transformer /path/to/qwen_image_2.1_Q6_K.gguf
~~~

## Models and formats

### GGUF

Split archives (`-00001-of-0000N`) load from their first shard. Every
quantization type llama.cpp writes is readable, plus NVFP4 and the Q2_0
type. Which kernel serves a tensor depends on where it runs:

- **Dense projections on the GPU**: all of F32, F16, BF16, the K-quants,
  Q4_0, Q8_0, the IQ family including IQ4_NL, IQ1_S and IQ1_M. Q2_0 dense
  tensors are requantized to Q8_0 on upload.
- **Routed experts on the GPU** (grouped kernels): Q2_K, Q4_K, Q5_K, Q6_K,
  Q4_0, Q8_0, Q2_0, IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS,
  IQ4_NL and NVFP4. Q3_K experts run on the CPU.
- **Routed experts on the CPU**: every type above except IQ1_M, with
  AVX-512 VNNI kernels where the host has them. IQ1_M routed experts are
  unsupported, and an IQ1_M LM head is requantized to Q8_0.
- **BailingMoE3** has grouped GPU expert kernels for Q4_K and Q6_K only;
  other types run one expert at a time, correctly but slowly.

### Safetensors

A safetensors checkpoint (Qwen 3.5 family and BailingMoE3) is packed to a
quantization on first open and cached beside it. On a terminal the CLI asks
which, listing sizes and marking cached ones; `--quant` or
`FLYWEIGHT_HF_QUANT` answers ahead of time, and a non-interactive run takes
`Q6_K`. Choices: `IQ2_XS`, `Q2_K`, `IQ3_XXS`, `Q3_K`, `IQ4_XS`, `Q4_K`,
`Q5_K`, `Q6_K`, `Q8_0`, `F32`.

- Pick the largest target that fits VRAM, not the largest you can pack. A
  dense block that does not fit runs on the CPU at about 3 ms per token.
  `--gpu-cache-mib` pins which blocks spill on a card shared with a desktop.
- `Q2_K` and `Q3_K` are refused on MoE checkpoints. `IQ4_XS` is the smallest
  MoE target below `Q4_K` whose experts stay on the GPU.
- `IQ2_XS` needs an importance matrix. An `imatrix.dat` beside the checkpoint
  is used automatically; `--imatrix PATH` names one elsewhere and `off`
  disables it. `flyweight imatrix MODEL --text calibration.txt` gathers one
  over any Qwen-family model, in llama.cpp's `.dat` layout.
- `IQ3_XXS` packing takes minutes rather than seconds, once.
- A spilled dense block in a codebook format is re-encoded to Q3_K for the
  host kernels, which is lossy. `FLYWEIGHT_HOST_FFN_FORMAT` picks `q2_k`,
  `q3_k`, `q8_0` or `off`.

### Speculative decoding

| Family | Mechanism |
| --- | --- |
| Qwen (all) | `--mtp-drafts N` with the checkpoint's draft block or a `--mtp-model` overlay. Drafting is on from the first token, timed against plain decode now and then, and paused where it turns out slower. `N` is a limit, not a target: on Qwen4-35B-A3B and Qwen3.8-Flash-Next a chain of drafts ends where the chance that all of it is right falls below 0.35 (`FLYWEIGHT_MTP_MIN_CHANCE`), and a round whose first draft already does runs as a plain decode step. On Qwen4-35B-A3B NVFP4 `7` measured fastest with the MTP weights Qwen published on 2026-12-07; with the original ones more than `1` gains little. The draft block takes its memory from the expert cache, which that timing cannot see: with a small `--gpu-cache-mib`, compare against a run without it. |
| DeepSeek-V4-Flash | `--mtp-model` pointing at the DSpark draft GGUF |
| BailingMoE3 | draft block loads; the server does not drive it yet |
| Qwen without a draft block | `FLYWEIGHT_LOOKUP_DRAFTS=N` (up to 7): prompt-lookup self-speculation, worth 10-15% on code, neutral on prose |
| Mistral 5 | `--mtp-drafts 1 --mtp-model mtp-NemoChonk-....gguf`, the draft file made for the model; GPU only, one token ahead whatever `N` says. A guess is checked when the draft block gives it a chance of 0.7 or more, and drafting rests where guesses do not pay. Same replies with and without it on an RTX 5070 Ti Laptop: 62 to 74 tokens/s with MXFP4 experts, 48 to 52 with IQ3_XXS; separate runs vary and gained less. It guesses among the first 65,536 tokens of the vocabulary (`FLYWEIGHT_MISTRAL5_DRAFT_WORDS`), where the common ones are |
| Gemma 4, Laguna, Muse Glimmer, K2-Horizon, LFM2, Nemotron H | none |

Every verified token passes through the request's own sampler, so a
drafting request answers as a non-drafting one would.

## Other commands

| Command | What it does |
| --- | --- |
| `flyweight generate MODEL --prompt TEXT` | print one response and exit (`--max-tokens`, `--temperature`, `--seed`, `--enable-thinking`) |
| `flyweight benchmark MODEL` | preparation, prefill and steady decode timings as JSON (`--chat`, `--iterations`, `--cold-cache`) |
| `flyweight inspect MODEL` | metadata, resolved config and tensor list as JSON |
| `flyweight plan MODEL` | load with serve's placement flags and print where weights, KV and experts went in VRAM and RAM (`--json`); serve prints the same at startup |
| `flyweight tune MODEL --context N` | find the fastest serve settings for this model on this machine by timing real servers: expert placement, KV precision, MTP drafts, dense requant, prefill paths, CPU threads, expert paging, tried one at a time and kept only when a win repeats; the winner is checked against a prompt that fills the context (`--goal balanced\|prefill\|decode`, `--time-limit` minutes, default 20, `--skip`, `--json`). `--advise chat\|code\|documents` reports on each setting instead: what it gains in that kind of work, and what you give up for it; `--check` only times the given settings and tries a long text |
| `flyweight imatrix MODEL --text FILE` | gather an importance matrix |
| `flyweight probe MODEL` | run a few tokens and dump runtime counters |
| `flyweight doctor` | check the install |
| `flyweight transcript-audit DIR` | explain a coding harness's failed edits from a request dump |

For repeatable comparisons, `python -m flyweight.runtime_benchmark run` writes
JSONL across prompt lengths and `compare` diffs two files. Run GPU benchmarks
alone on the card: another process changes free VRAM and therefore the
automatic expert-cache size.

`transcript-audit` answers one question: when a harness's edit replaced text
that was not in the file, did the model edit blind, or did the file content
get lost between the client and the model? With
`FLYWEIGHT_TRANSCRIPT_DUMP=DIR` set, `serve` writes one JSON file per request
holding both what the client sent and what the model saw.

## Environment variables

| Variable | Meaning |
| --- | --- |
| `FLYWEIGHT_API_KEY` | default for `--api-key` |
| `FLYWEIGHT_HF_QUANT`, `FLYWEIGHT_HF_IMATRIX` | defaults for `--quant` and `--imatrix` |
| `FLYWEIGHT_HF_CACHE` | where packed safetensors go; `off` disables the cache |
| `FLYWEIGHT_TRANSCRIPT_DUMP`, `FLYWEIGHT_TRANSCRIPT_PROMPT=0` | request recording for `transcript-audit`; `=0` stores a digest instead of the prompt |
| `FLYWEIGHT_LOOKUP_DRAFTS` | prompt-lookup speculation, above |
| `FLYWEIGHT_MTP_MIN_CHANCE` | how likely a whole chain of Qwen4 or Flash-Next drafts must be, above (default 0.35) |
| `FLYWEIGHT_MTP_MIN_P` | instead, end a chain at the first draft whose own probability is below this; `0` drafts every round in full |
| `FLYWEIGHT_SHARED_EXPERTS=0` | when checking drafts, read an expert again for every word that uses it. Replies do not change |
| `FLYWEIGHT_VERIFY_FUSED=0` | when checking Qwen4 drafts, launch the sparse-attention layers and the shared expert step by step, as before 0.57.3, instead of as one recorded sequence with fused steps. `1` keeps only the attention part, `2` only the small steps. The attention part rounds differently, so replies can too |
| `FLYWEIGHT_FEW_ROWS=0` | when checking drafts, multiply the dense Q8_0 projections and the routers on the kernels used before 0.57.1, whose time grows with every word checked. Rounding differs, so replies can too |
| `FLYWEIGHT_MTP_DRAFT_VOCAB` | how many of the first vocabulary tokens a Qwen4 or Flash-Next draft scores (default 65536; `0` scores all). Replies do not change, only how many drafts are accepted, and text mostly outside the list, such as Hebrew or Chinese, goes back to the whole vocabulary by itself |
| `FLYWEIGHT_MTP_FUSED=0` | run a Qwen4 draft block on the separate kernels it used before 0.56.6 |
| `FLYWEIGHT_MISS_PREFETCH` | how many experts per layer the CPU reads ahead of the GPU's routes, by a guess from the previous layer (default 3, `0` is off). Replies do not change |
| `FLYWEIGHT_DS4_EXPERT_CACHE_MIB` | a GPU expert cache for DeepSeek-V4 |
| `FLYWEIGHT_QSA=0`, `FLYWEIGHT_QSA=1` | Qwen4's learned sparse attention (QSA). By default it runs only with a q8_0 KV cache (`--cache-type-k q8_0 --cache-type-v q8_0`), the one its fast prefill and decode kernels read; with any other cache the sparse layers run dense. `=0` always runs them dense, `=1` forces QSA on any cache (slow prompt reads outside q8_0) |
| `FLYWEIGHT_FP4_ACTIVATIONS=0` | keep 8-bit activations for NVFP4 experts in prompt processing. By default, on RTX 50-series cards, prompts of 64 tokens and up run NVFP4 experts with 4-bit activations on the FP4 tensor cores (W4A4). Decode always uses 8-bit |
| `FLYWEIGHT_DOORBELL=0` | split each layer's experts into GPU cache hits and CPU misses on the host. By default the GPU does it for NVFP4, K-quant and IQ experts, and for Mistral 5's, on NVIDIA cards, which is about a quarter to a third faster on Windows. Replies can differ slightly between the two |
| `FLYWEIGHT_ELASTIC_KV=0` | reserve a Qwen4 conversation's KV memory for the whole `--context` up front. By default, with one slot on an NVIDIA card, it takes GPU memory as the conversation grows, and until then that memory holds more experts, so a large `--context` costs short conversations almost nothing |
| `FLYWEIGHT_TOKEN_TABLE_HOST=0`, `FLYWEIGHT_CHECKPOINTS_HOST=0`, `FLYWEIGHT_SHORT_KV_STAGE=0` | keep a Qwen4 model's token table, its prompt checkpoints and a full-length KV staging buffer in GPU memory. By default the GPU reads the first two from RAM and the buffer covers only short conversations, which leaves about 1.2 GiB more for experts. Replies can differ slightly, as more experts then run on the GPU |
| `FLYWEIGHT_SPLIT_HEAD=0` | keep a Qwen4 model's output matrix whole. By default it is split by bits on the GPU, in the same memory: the upper four bits rule out nearly every word at half the reads, and the rest are scored exactly. Replies pick the same words from the same scores |
| `FLYWEIGHT_SAMPLING_PICKS=0` | multiply by the output matrix again for every sampled word. By default the pass that produced the words also brings back their best candidates. Replies do not change |
| `FLYWEIGHT_EXPERT_PROFILE` | `serve` and `generate` count which experts a model's replies use, and the next start fills the GPU's expert cache with those instead of leaving it empty. The file, in `expert-profiles` in Flyweight's data folder, holds one number per expert and nothing of what was said. `0` turns it off, for replies that repeat exactly from one start to the next; a path keeps the file there |
| `FLYWEIGHT_V2_MLOCK=1` | lock the mapped model in RAM |
| `FLYWEIGHT_TOOL_GRAMMAR=0`, `FLYWEIGHT_RESPONSE_GRAMMAR=0` | disable the tool and JSON sampler constraints |
| `CUDA_PATH`, `CUDA_HOME` | where NVRTC and the CUDA headers are looked for |
| `ROCM_PATH` | where the HIP runtime and hipRTC are looked for after the loader path |

The native runtime reads many more `FLYWEIGHT_*` switches (`_PROFILE`,
`_TRACE`, kernel A/B toggles such as `FLYWEIGHT_CUDA_GRAPHS=0` and
`FLYWEIGHT_PREFILL_PIPELINE=0`). They exist for measurement; leave them unset
when serving.

## Limitations

- CUDA is the main accelerator. ROCm (`--backend rocm`) is experimental:
  RDNA only, Linux only, no tensor-core kernels, cuBLAS and NVFP4 paths off.
  `--backend cpu` runs everything on the host.
- Two platforms ship wheels; everything else builds from source.
- No embeddings, audio, fine-tuning or hosted-tool APIs. Response records
  are process-local, and so are prompt caches unless `--cache-dir` is set.
- Qwen3.8-Flash-Next's MTP needs a release with a draft block (the Q4_K_XL
  builds) or the standalone MTP file.
- Vision covers still images through a GGUF `mmproj` on the Qwen 3.5 family
  and Flash-Next, and through Mistral's folder on Mistral 5 (GPU only). The
  Qwen safetensors loader drops the tower. Towers with
  deepstack layers are refused.
- Gemma 4 has no MTP and its routed experts must be Q4_0 (the QAT release).
- BailingMoE3 interleaves its slots rather than batching them, so
  `--parallel` removes waiting but does not multiply throughput, and it has
  no expert paging: a model that does not fit runs on the host entirely.
- Laguna supports only the per-head attention gate; larger Laguna
  checkpoints with the per-element gate are rejected at load.
- LFM2 decodes its `--parallel` slots one after another rather than in one
  batched step, and LFM2-VL's vision tower is not wired.
- Nemotron H runs its routed experts on the CPU (no GPU kernel for its gateless
  relu² experts yet), so `--expert-mode auto` keeps them there and `resident`
  is refused; its `--parallel` slots decode one after another.
- Mistral 5 ignores `--expert-mode`, `-ngl` and `--cache-dir`;
  `--gpu-cache-mib` sizes its expert cache. On Windows that cache gives
  video memory back when the system cuts the process's budget (a browser on a
  monitor the same GPU drives), and takes it again later;
  `FLYWEIGHT_GPU_YIELD=0` keeps it all. Its KV cache takes every
  `--cache-type` on the GPU (on the CPU it stays `f32`); with `turbo3` or
  `turbo4` keys, the sparse-attention index keys are kept in `q8_0`, and
  `auto` stops at `q8_0`. Its cache is small (8 attention layers of one 256-wide
  key and value head, 10 KB a position in f16) and attention reads only the best
  2,048 positions, so a smaller type buys context length, not speed: `q8_0`
  and `turbo4` decode a little slower than `f16`. Its `--parallel` slots decode
  one after another.
- Text is not NFC-normalized before tokenizing, so a decomposed accent can
  tokenize differently from the reference tokenizer.
- Special-token spellings inside message content (`<|im_start|>`,
  `<tool_call>`, `<think>`) are tokenized as the control tokens, as the HF
  and llama.cpp tokenizers do. A client relaying untrusted text should strip
  them. Mistral 5 is the exception: message content there is always text.

## Development

~~~bash
pip install -e '.[test]'
python -m flyweight.native_build     # same build tree, plus contract tests and benchmarks
ctest --test-dir build/native --output-on-failure
pytest -q                            # ~3 minutes; --run-slow adds the parity tests
ruff check src tests bench tools native/tools setup.py && mypy src/flyweight
~~~

Never keep an editable and a regular install in one environment; the regular
one wins every import, and `doctor` reports the shadowing. Never copy a new
library over a loaded one; `native_build` installs it by rename.

The chat UI is a Vite + React app in `web/`, and its build is committed under
`src/flyweight/ui/` so the wheel ships it without Node. After changing
`web/`, run `pnpm build` there and commit the output; CI fails on a stale
bundle.

`FLYWEIGHT_TEST_MODEL=/path/to/model.gguf` opts the suite into the real-model
tests. `tools/check_*.py` are parity checks that need real weights.

Where things live:

- `native/src/v2_runtime.cpp`: GGUF parsing, memory planning, scheduling,
  prefix reuse, sampling and the C ABI; `v2_mtp_verifier.inc` (prefill
  driver and MTP), `v2_vision.inc` (the tower), `v2_diffusion.inc` (the image tower, Z-Image), `v2_qwenimage.inc` (Qwen-Image-2.1)
- `native/src/gpu_driver.cpp`: CUDA driver, NVRTC, cuBLAS, graphs, transfers;
  the same table filled from HIP and hipRTC for ROCm, whose translation of the
  kernel corpus lives in `flyweight_hip_prelude.hpp`
- `native/include/flyweight_v2_qwen_kernels.hpp` and siblings: the CUDA
  kernel source, JIT-compiled by NVRTC and also compiled as host C++ for
  `--backend cpu`; `flyweight_v2_format_dispatch.hpp` maps tensor formats to
  kernels
- `native/include/flyweight_v2_bailing.hpp`, `flyweight_v2_deepseek4*.hpp`,
  `flyweight_v2_hf*.hpp`, `flyweight_v2_tool_grammar.hpp`: the BailingMoE3
  and DeepSeek-V4 runtimes, the safetensors loader and packer, the sampler
  grammar
- `src/flyweight/cli.py`, `v2.py`, `v2_server.py`, `server.py`: the command
  line, the ctypes bindings, the engine thread, the HTTP protocols;
  `deepseek4_server.py` and `dspark.py` for DeepSeek-V4; `images.py` and
  `vision.py` for image generation and input
- `plans/`: dated design records, each with a status line, for what was
  built and what was measured and dropped

See [CONTRIBUTING.md](CONTRIBUTING.md) for how changes land, including the
version-bump rule, and [SECURITY.md](SECURITY.md) for reporting a
vulnerability.

## License

Apache-2.0.
