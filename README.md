# Yache Voice (yache-local-voice)

One plugin, one full local voice pipeline for Hermes Desktop:

| Engine | What it does |
|---|---|
| **TTS** | Qwen3-TTS 1.7B via ggml `qwen.dll` — zero-disk streaming PCM playback, VRAM released right after each answer. Provider name `qwen3-tts` (host-config compatible). |
| **STT** | Local faster-whisper (CPU int8) inside a plugin-owned Python environment the panel can build in one click. Provider name `local-stt`. |
| **Wake word** | The host's **official built-in** sherpa-onnx KWS engine (`wake_word.provider: sherpa`). This plugin does not replace it; its dashboard just exposes the official settings. Chinese wake phrases are currently **unsupported** — they need native pinyin tokenization in Hermes (upstream #110087 / #121650 / #124849); English phrases work with the stock engine today. |
| **Read-aloud smarts** | Numbers, times and units are spoken in the sentence's own language: "Call me at 9:05" reads as natural English, "明天 8:03 开会" as natural Chinese. English text never leaks Chinese syllables. |

Downloads are explicit. The speech-to-text environment, a whisper model,
the TTS weights and the CUDA acceleration pack are fetched only when you
press a button in the panel. The one automatic fetch happens at setup: if
the bundled `libsndfile_x64.dll` is missing, the plugin retrieves it once
from the official PyPI soundfile wheel — SHA-256-pinned, written only
after verification — at plugin registration, and again in the worker
right before first synthesis if that early fetch could not reach the
network. A missing engine returns control to the host with a clear
diagnostic instead of substituting something else.

## Installation

A one-click install through the official Hermes plugin catalog is in the
review queue; until it lands, use the manual route below (about one minute,
no command line required). The engines ship as Windows x64 binaries.

1. Download this repository (Code ▼ → **Download ZIP**, or `git clone`) and
   unzip it anywhere.
2. From the unzipped folder, copy everything **except** `desktop/`, `docs/`
   and dot-files (so: `__init__.py`, `plugin.yaml`, `dashboard/`,
   `vendor/`, `yache_engine/`, plus the license/changelog files) into a new
   folder:
   `%LOCALAPPDATA%\hermes\plugins\yache-local-voice\`
   Check: `...\plugins\yache-local-voice\plugin.yaml` must exist.
3. Copy the single file `desktop\plugin.js` to:
   `%LOCALAPPDATA%\hermes\desktop-plugins\yache-local-voice\plugin.js`
   (create the `yache-local-voice` folder if it does not exist — that one
   file is the whole UI panel).
4. **Quit the Hermes desktop app completely** and open it again. A full quit
   reloads both the gateway plugin and the panel; closing the window or
   pressing Ctrl+R is not enough.
5. Open **Settings → Plugins** and switch the plugin on. Heads-up: a freshly
   installed plugin usually does **not** show up in the default list view —
   you have to type the full name `yache-local-voice` into the **search box**
   at the top of the page; the entry (and its enable switch) only appears
   through search. Toggle it on, then quit and reopen the app once more
   (same as step 4) so the panel comes alive.
6. A new icon appears in the status bar — click it, then open the console.
   Everything else is downloaded on demand: press **Download model** on the
   TTS tab to fetch the Qwen3-TTS GGUF weights; NVIDIA users can install the
   CUDA acceleration pack (the GPU package in this repository's Releases,
   `yache-cuda-windows-x64.zip`, fetched on demand) from the same tab; the
   STT tab builds its own local transcription environment with one click.
   The first synthesized sentence is the acceptance test — if you hear it,
   everything downstream is wired correctly.

For a source install the layout is identical: the repository root *is* the
plugin body (skip `desktop/` and `docs/`), and `desktop/plugin.js` mirrors
to `desktop-plugins/yache-local-voice/plugin.js`.

The native engine DLLs in `vendor/qwentts_cpp/lib/` are built from the
sources vendored under `third_party/` by this repository's own CI, with
SLSA build provenance — see [docs/engine-provenance.md](docs/engine-provenance.md).

## Screenshots

The one-glance status bar, the console doctor screen and the four settings pages:

![QuickPanel — live status and one-click actions in the status bar](docs/screenshots/01-quickpanel-status.png)

*QuickPanel: engine state, VRAM hint and quick actions, always one click away in the status bar.*

![Console — overview home](docs/screenshots/02-console-home.png)

*Console home: the doctor report — engine paths, versions and every health light in one screen.*

![Console — TTS synthesis tab](docs/screenshots/03-panel-tts-synthesis.png)

*TTS tab: pick a voice, type, listen — plus voice cloning in one click.*

![Console — voice cloning tab](docs/screenshots/04-panel-voice-cloning.png)

*Cloning tab: model download ladder, CUDA accelerator status, and building a new voice from a reference clip.*

![Console — wake-word conversation tab](docs/screenshots/05-panel-wake-conversation.png)

*Wake tab: tune the official sherpa-onnx keyword engine and hold full wake conversations.*

![Console — speech-to-text tab](docs/screenshots/06-panel-stt-transcription.png)

*STT tab: one-click build of the plugin-owned Python environment, offline transcription of files or microphone.*

## Build provenance (supply-chain trust)

Every binary Yache Voice runs on your machine is compiled from source
**in this repository** — there are no black-box binaries:

- **CPU engine** — the four Qwen3-TTS/ggml DLLs under
  `vendor/qwentts_cpp/lib/` are built from in-tree source: the exact
  upstream `qwentts.cpp` sources (pinned at its 6fae9291 commit, including
  the ggml submodule) live in `third_party/qwentts.cpp/`, and GitHub
  Actions (`.github/workflows/build-engine.yml`) rebuilds them on every
  `engine-v*` tag with a post-build `qt_version` handshake self-check.
- **CUDA accelerator pack** — the 45-DLL pack (CUDA 12.4.1 + cuBLAS
  runtimes, cubins for sm_86/89/90 plus PTX for future GPUs) is compiled
  by the CI `build-cuda-pack` job from the same in-tree sources. It ships
  as a *versioned* Release asset, and its SHA-256 and exact byte size are
  pinned in the plugin source, so the download is verified byte-for-byte
  before anything is loaded.
- **Verify it yourself** — both builds publish
  [SLSA build provenance](https://slsa.dev) from their Actions runs:

  ```bash
  gh attestation verify <file> --repo LuuMoss/yache-local-voice
  ```

## Disclosure (catalog rule 13)

- **Config keys written by the dashboard panel** (through the official
  config writer, `hermes_cli.config`):
  - `voice.stop_phrases` — voice-conversation stop-word table
  - `wake_word.start_new_session` — continue current session vs start a
    new one on wake
  - `wake_word.phrase` + `wake_word.sherpa.model_dir` — wake-phrase
    editor (saved only after the engine really loads the new model)
  - `stt.local.model` + `stt.local.language` — speech-to-text engine
    selection (saved only after a real offline load + silence probe)
  These keys also have official settings elsewhere in the app; the
  panel is a convenience editor, not a parallel store.
- **Spawns short-lived worker subprocesses** for TTS synthesis and STT
  transcription (the plugin's own scripts under `yache_engine/`, plus
  the user-provided engine runtimes described below). No arbitrary
  shell commands.
- **Network**: one automatic setup fetch plus four user-clicked fetches,
  nothing else. The automatic one runs at plugin registration — and is
  retried in the worker right before first synthesis if the file is still
  missing: `yache_engine/libsndfile_setup.py` downloads the official
  `soundfile-0.14.0` win_amd64 wheel from PyPI (SHA-256-pinned; the DLL
  is written only after verification) so the vendored soundfile stack has
  its `libsndfile_x64.dll`. The user-clicked ones: (1) the TTS model
  download (Qwen3-TTS GGUF weights from huggingface.co); (2) the CUDA
  acceleration pack (this repository's Release asset, SHA-256 and byte
  size pinned); (3) the ASR environment install, which downloads packages
  through the pip mirror you already configured, with one automatic retry
  against pypi.org when the mirror lacks one; (4) the STT model download,
  which pulls a faster-whisper model from huggingface.co into the
  standard Hugging Face cache (`HF_HOME`). Save/verify probes only use
  what is already cached; no other runtime download happens on its own.
- **GPU**: TTS synthesis loads a ~2 GB model into VRAM and releases it
  after every playback; a pre-flight free-VRAM gate automatically falls
  back to CPU when the chat model occupies the GPU.
- **No credentials**: everything runs locally; no API keys are read or
  stored.
- **Model files are user-provided** (Qwen3-TTS GGUF tier; the Python
  environment whisper needs is built by the panel's installer into
  `HERMES_HOME/stt/.venv`). Voice-clone registration appends entries to
  the shared `HERMES_HOME/voices/registry.json` and writes the clip
  under `HERMES_HOME/voices/`. Paths resolve via `YACHE_*` env vars →
  `HERMES_HOME/yache-voice.json` → platform defaults; the panel shows
  what is missing. The wake word model cache (~13–16 MB) is downloaded
  by Hermes core itself, not by this plugin.

## Speech-to-text environment (survives Hermes upgrades)

Speech recognition needs two Python packages that Hermes core does not ship
(faster-whisper and PyAV). They go into an environment the plugin owns,
never into the gateway's own Python environment:

    <HERMES_HOME>/stt/.venv

`<HERMES_HOME>` is where Hermes keeps your data: `%LOCALAPPDATA%\hermes` on
Windows, `~/.hermes` on Linux and macOS. The official updater replaces the
gateway environment every time it changes dependencies, so anything
installed there disappears quietly — speech recognition included. This
folder is outside that reach: upgrading Hermes (new source, new gateway
environment, new dependency lock) leaves it in place and the plugin keeps
working with no reinstall.

**How to install it:** open the panel's speech-to-text section and press
"安装 ASR 环境 / Install ASR environment". The section first states what is
missing (no environment / environment without the engine / engine
verified / an external interpreter in use), and that button is the only
thing in this section that touches the network. A full install runs four steps — wipe,
create the environment, download packages, verify — and the panel follows
them live from the same routes (`GET /stt/env/install/status` reports the
current step, a step-based percentage and elapsed seconds), so what the
bar shows is what the process actually completed. When only the packages
are missing the run shrinks to two steps (pip, verify) and repairs the
environment in place instead of rebuilding it. Pressing again while a run
is in flight is refused rather than stacked, and a rebuild is offered once
the environment is ready.

On where the packages come from: the first attempt lets pip use whatever
index is already configured on the machine (a corporate or CN mirror works
as usual), and only if that attempt fails does it retry once against
`pypi.org`; the job records which one served the packages, so a slow mirror
is visible in the log rather than guessed at. Nothing is upgraded or
touched outside `<HERMES_HOME>/stt/.venv` — the system Python, the Hermes
runtime and every other plugin keep their own dependencies.

Nothing is called ready before it works: the last step really starts a
worker inside the new environment, imports faster-whisper there and reads
its version back, and the row only shows the engine as verified once that
came back (the same probe runs again whenever the section is opened, so a
half-deleted environment cannot keep claiming to be fine). A failed step
keeps its error plus the log tail in the panel. The row also reports the
free space on the drive, and a fresh install refuses to start below 1.5 GB,
because the environment plus the first whisper model need that room.

**Already have a Python where faster-whisper works** (shared with another
tool)? Put its interpreter path into the panel's interpreter field. The
plugin uses that path for as long as it verifiably loads faster-whisper and
falls back to its own environment the moment it stops working. Empty means
"use the plugin's own environment", which is the upgrade-proof default.

## Optional experimental: read-aloud wake gate

`HERMES_HOME/yache-voice.json` may set `"wake_gate": true` (default
false = stock wake semantics). When on, the plugin asks the live wake
detector to ignore its own TTS audio mid-answer. This is a fail-soft
read of host state, not a behaviour takeover; a host-side half-duplex
hook would make it obsolete.

## Version history

- **0.1.1** — both engine binary sets (CPU DLLs and the 45-DLL CUDA
  accelerator pack) rebuilt from source in this repository's CI with SLSA
  attestation; the CUDA pack now ships as this release's versioned asset
  with its SHA-256 pinned in source; the vendored `libsndfile` payload was
  dropped in favour of the host's `soundfile`. See `CHANGELOG.md`.
- **0.1.0** (2026-11-19) — first public release: local voice-cloning TTS (Qwen3-TTS 1.7B), self-managed STT environment with on-demand install and weights download wizard, wake word on the official built-in sherpa-onnx KWS engine, and a one-click CUDA accelerator pack shipped as GitHub Release asset `cuda-pack-v1`.
