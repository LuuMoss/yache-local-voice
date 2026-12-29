# Changelog

## 0.2.1 — Catalog review round 3: single-source libsndfile download, plugin-scoped error log, honest network disclosure (2026-12-29)

### Changed
- **libsndfile is fetched from official PyPI only**: the Tsinghua mirror fallback leg of `yache_engine/libsndfile_setup.py` is removed. The SHA-256-pinned `soundfile-0.14.0` win_amd64 wheel is now fetched from the official `files.pythonhosted.org` path alone; the pin and the write-after-verification behaviour are unchanged. A failed fetch reports failure instead of switching sources — a mirror could once have served bytes from a different index.
- **The network disclosure describes the real behaviour**: the README no longer claims "nothing is fetched behind your back". It now names the one automatic setup fetch (the SHA-pinned official soundfile wheel at plugin registration, retried in the worker right before first synthesis if the DLL is still missing) and the four user-clicked fetches (TTS model, CUDA acceleration pack, ASR environment, STT model). The `plugin.yaml` description drops "Fully offline" for the same reason, and `docs/engine-provenance.md` drops the mirror wording.

### Fixed
- **The global error net is scoped back to this plugin**: `hookGlobalErrorNet` logged every `error` / `unhandledrejection` on the shared desktop window into the plugin's debug log — including the host's own and other plugins' errors. It now records only events whose source file, stack or message mentions "yache"; everything else passes silently.

## 0.2.0 — Catalog review: retire the wake shim, CI-matched engine DLLs, release assets out of tree, libsndfile fetched at setup (2026-12-23)

### Changed
- **Wake detection left entirely to Hermes (catalog rule 9)**: the plugin-side Chinese-compatibility shim `yache_engine/wake.py` is removed. It subclassed the host's `_SherpaKwsEngine` and swapped `sherpa_onnx.text2token` during its build window — an in-place core rebind the catalog's "no runtime overrides" rule does not allow. Chinese wake phrases are therefore unsupported until Hermes ships native pinyin tokenization (hermes-agent #110087 / #121650 / #124849); English phrases work with the stock engine today. Wake detection, the read-aloud wake gate and the wake-phrase / wake-model panels are unchanged — they always talked to the host's official engine.
- **Panel wording follows the engine reality**: the wake-word card is retitled "Wake word (English)" — the bilingual title, the model auto-pick copy and the Chinese example phrase are gone with the shim. CJK phrases are simply not spellable by the stock engine's BPE front-end: they now surface as unheard when wake re-arms (the host's own "cannot spell it" report) instead of quietly working through the retired shim. The English gigaspeech model remains the auto-download default.
- **libsndfile is fetched at setup, not committed**: `vendor/_soundfile_data/libsndfile_x64.dll` is no longer a binary in the tree. The new `yache_engine/libsndfile_setup.py` fetches it from the SHA-256-pinned official `soundfile 0.14.0` win_amd64 wheel (PyPI primary, Tsinghua mirror fallback; the DLL is written only after the wheel's SHA-256 verifies) and runs at plugin registration and again in the worker right before `soundfile` is imported. The `verify-soundfile` CI job becomes a pin-validity check: it verifies the pinned wheel, confirms the committed `.py` stack still matches it, places the wheel's DLL where the setup fetch puts it, and attests it. The DLL is removed from the catalog's `attested_binaries`.
- **The read-aloud language switch now means "Chinese-first", not "Chinese-only"**: with the Chinese reply mode on, the model still writes Chinese-first — but English letters and words (GPU, Python, API) are allowed in the reply body and are read aloud by the TTS engine, instead of being silently stripped before synthesis. URLs, file paths, code blocks and raw commands are still stripped. The generation-side rule (`yache_engine/zh_reply.py`), the worker's pre-synthesis text filter (`yache_engine/worker.py`) and the panel copy (Chinese and English) were updated together.

### Fixed
- **Engine DLLs now match what CI builds**: the `build` job previously attested the committed `vendor/qwentts_cpp/lib/*.dll` without ever comparing them against a fresh build (the attested bytes came from an older commit). The four DLLs are re-committed from a fresh `build-engine` run, and a new hard-match gate fails the job whenever the built DLLs differ from the committed ones — so the SLSA attestation genuinely describes the shipped binaries.
- **Wake-phrase saves no longer lock out behind an unspellable phrase**: the panel's verify-before-write was verifying the phrase already in the config, not the phrase being saved — the host's phrase routing reads the config file and ignores the builder argument. Once an unspellable phrase was saved, *every* later save failed whatever was typed (the verification kept rebuilding the unspellable old phrase). The save now writes the phrase under test first (model dir untouched), verifies the candidate models against it, and rolls the phrase and model dir back untouched when every candidate rejects it.

### Removed
- **Release assets out of the install tree**: the seven historical plugin zips + SHA256SUMS under `release-assets/` (v0.1.3–v0.1.9) are no longer tracked in git — they live on GitHub Releases. The in-app updater is already gone (the catalog bans self-updaters), so nothing referenced them.

## 0.1.9 — Catalog review: scoped wake fallback, explicit env whitelist, libsndfile provenance (2026-12-20)

### Changed
- **Wake-word fallback scoped to the plugin's own engine build**: the Chinese ppinyin fallback no longer rebinds `sherpa_onnx.text2token` process-wide at registration. It now subclasses the host's `_SherpaKwsEngine` — registered through the host's own documented re-export seam in `listener.py` ("_build_engine resolves the _PROVIDERS names on THIS module so a test (or plugin) can swap one engine") — and swaps the library function only for the duration of that build, restoring it immediately afterwards (`finally`). The core engine class is never modified; every other consumer in the process sees the untouched library function. Still fail-open and idempotent; models that ship a bpe model are unaffected.
- **Worker environment: explicit variable selection**: the `HF_*`, `PIP_*` and `UV_*` whole-family prefixes are gone from the child-environment whitelist. Only variables some code in this repo actually reads now crosses the spawn boundary (`HF_ENDPOINT`, `HF_HOME`, `HF_HUB_CACHE`, `HF_HUB_OFFLINE`, `HF_HUB_DISABLE_XET`, `PIP_INDEX_URL`, `PIP_EXTRA_INDEX_URL`); the rest of those families — `HF_TOKEN` included — stay behind. The `UV_*` family had zero readers (the installer spawns pip, never uv) and was removed. The plugin's own `VA_*` / `QWEN3_TTS_*` / `CUDA_*` families are unchanged.

### Added
- **libsndfile build provenance**: `vendor/_soundfile_data/libsndfile_x64.dll` now carries a SLSA attestation. A new `verify-soundfile` CI job downloads the official `soundfile 0.14.0` win_amd64 wheel from PyPI (URL + SHA-256 pinned in the workflow) and requires the vendored DLL to be byte-identical to the wheel payload before attesting it; the vendored `soundfile.py`, `_soundfile.py` and `COPYING` match the same wheel byte-for-byte. The DLL is listed under `attested_binaries` in the catalog entry. The four engine DLLs are re-attested from the pinned commit by the same workflow run.

## 0.1.8 — Chinese wake word carried by the plugin (2026-12-18)

### Added
- **Plugin-carried Chinese wake-word support**: the official sherpa-onnx KWS engine hardcodes bpe tokenization, but the newer Chinese and bilingual keyword models ship pinyin vocabularies without a bpe model. The plugin now wraps the tokenizer at registration and transparently falls back to the pinyin front-end when the bpe model is absent, so a Chinese wake phrase builds and listens correctly. Because the plugin directory is never touched by official upgrades, this fix survives them permanently; it is fail-open and idempotent, and models that do ship a bpe model are unaffected.

### Changed
- **Wake-word download source updated**: the Chinese wake model offered by the panel's auto-download is now the bilingual zh-en 3M package (2025-12-20) instead of the older wenetspeech-only 2024 package, so mixed Chinese/English wake phrases are supported out of the box.


## 0.1.7 — catalog-review compliance + echo & duplicate read-aloud fixes (2026-12-16)

### Added
- **Duplicate read-aloud safety net**: when context compression re-injects a recent reply under a new message id, the desktop frontend used to read it aloud a second time. The synthesis boundary now remembers the fingerprint of every text actually spoken; a byte-identical repeat within a 15-minute window is skipped (silent), so each reply is heard once. Only successful synthesis is recorded, and switching voice always re-speaks the text.

### Fixed
- **Wake-word echo no longer re-triggers the wake switch**: when read-aloud text contained the wake word, the plugin's own playback could trip the wake detector and flip the conversation wake back on. The gate is now wired to the current wake engine, multi-segment read-aloud keeps the detector covered for the whole queued burst, and a buffered tail can no longer leak past the deadline.

### Changed
- **Subprocess environment is a whitelist (catalog review)**: engine / STT / installer child processes now receive only the runtime variables they need (a fixed exact list + the `VA_` / `QWEN3_TTS_` / `HF_` / `CUDA_` / `PIP_` / `UV_` families + proxies); provider API keys and other host secrets no longer cross the spawn boundary.
- **In-panel updater removed**: the official catalog pins an exact commit and forbids in-app self-update, so the update checker/button and its routes are gone; the footer version badge now reads from the official plugin registration. Upgrade via the plugin manager or by downloading the release zip.

## 0.1.6 — reliability hardening + Chinese-only read-aloud (2026-12-12)

### Added
- **Chinese-only read-aloud mode (new toggle)**: a "reply body language" dropdown in the TTS settings. Choose Chinese-only and every reply is filtered to pure Chinese before synthesis (URLs, paths and stray English words are stripped), and an llm_request middleware additionally instructs the model to answer in Chinese. Toggle in the panel or via POST /tts/skip-english; the default keeps the old read-as-is behavior.
- **Polyphonic-character correction table (196 entries)**: always-on tone-marked pinyin normalization across all three synthesis paths, applied after the language filter so annotations are not stripped.

### Fixed
- **Soundfile vendored into the package**: `vendor/soundfile.py` + `vendor/_soundfile.py` + `vendor/_soundfile_data/` ship with the plugin — read-aloud no longer dies with `No module named 'soundfile'` when the host Python environment lacks it (e.g. after removing the standalone tts-lab venv).
- **CUDA engine auto-wiring**: with `device: cuda` and no explicit `QWENTTS_CPP_LIBRARY`, the worker now points the engine at the CUDA `qwen.dll` of the installed acceleration pack — fixes `no GGML backend available` on release-layout installs. An explicitly set environment variable still wins (manual escape hatch).
- **VRAM gate can no longer be bypassed**: pinning `device: cuda` used to skip the free-VRAM pre-check entirely. A single source of truth (`_cuda_runtime_present()`) now gates both paths; when the CUDA runtime DLLs are missing, synthesis honestly falls back to CPU instead of failing at load.
- **Model loading moved inside the guard**: a load-time OOM used to escape the fallback ladder and drop the sentence; it now retries on CPU like any synthesis failure.
- **Only GPU failures stick the CPU switch**: transient errors (file locks etc.) used to pin the process to CPU forever; now only VRAM/backend-availability errors (`_GPU_FAIL_MARKERS`) trigger the sticky switch, everything else propagates.

Field note (2026-12-12 noise + skipped sentences): a VRAM-headroom collapse — the Q8_0 read-aloud engine needs ~3.1 GB while only ~2 GB was free, Windows paged the weights out and frame decoding slowed ~20x. The Q4_K_M tier fits the same headroom (measured 3.35 ms/frame); the three fixes above make such a collapse degrade cleanly instead of glitching.

## 0.1.5 — updater polish (2026-11-29)

**No more false alarm right after a successful update.**

- A finished install used to leave the panel's version verdict (cached up
  to 5 minutes to spare the network) untouched, so reopening the panel
  right away replayed the OLD version number and offered the very update
  you had just installed — a perfectly real update looked fake for a few
  minutes. The verdict cache is now dropped the moment the new files land;
  the panel reads "up to date" immediately.
- The guidance after an update now says **restart the gateway** (Command
  Center → Restart gateway) instead of "fully quit and reopen the app".
  Restarting the desktop app alone does not restart the gateway process
  that actually runs this plugin, so the new code never loaded on the
  first try — many users restarted twice before it clicked.
- After a gateway restart, the persisted "done" record is replayed only
  when its version matches what is installed now; an old success record
  can no longer masquerade as the current run's verdict.

Purely updater ergonomics: no config, model or voice data moves.

## 0.1.4 — CUDA back-end registration fix (2026-11-29)

**The accelerator you already downloaded is now loaded deterministically.**

- The engine's dependency preload list omitted `ggml-cuda.dll` on Windows, so
  the CUDA back-end in the accelerator pack was only ever picked up through
  implicit sibling-directory discovery — it happened to work, but nothing
  pinned it. The CUDA path is now registered explicitly, exactly like the
  Linux build already did.
- Purely a correctness hardening: the CPU-only and CUDA paths are unchanged,
  and a machine that has not installed the accelerator pack simply skips the
  now-listed name. No config, model or voice data moves.

## 0.1.3 — online updater (2026-11-23)

**Update yourself from the panel — no browser, no reinstall.**

- The panel footer now shows the installed version and a **Check update**
  button. When a newer release exists it turns into an amber **Update now**
  button beside a "New version" hint — one click downloads the release,
  verifies its SHA-256 and installs every file. Fully quit and reopen Hermes
  to load the new code; updates are never forced.
- **Changelog** opens the full release history inside the panel, fetched from
  the official repo; offline it falls back to the bundled copy.
- Before replacing anything, every old file about to be overwritten is
  archived into `HERMES_HOME/backups/yache-update-<timestamp>.zip`.
- Version probes travel raw.githubusercontent.com → jsDelivr → gh-proxy with
  automatic fallback; a failed probe stays silent and never disturbs the
  doctor lamps.

## 0.1.2 — desktop-half packaging fix (2026-11-23)

- The plugin zip now ships `desktop/plugin.js`, the desktop-half entry that
   Hermes Desktop's plugin loader reconciles into its hot-load scan root after
   an install. 0.1.1 shipped without it, so a fresh install showed no status-bar
   icon (a manual hot-load copy on the dev machine masked this).
- `desktop/plugin.js` is now a byte-identical twin of the root `plugin.js`
   (0.1.0 had shipped two divergent builds of this file).

## 0.1.1 — CI-built engine, supply chain closed (2026-11-23)

- Both engine binary sets are now compiled from source **in this
  repository's GitHub Actions**, with SLSA build provenance:
  - CPU: the four Qwen3-TTS/ggml DLLs (`third_party/qwentts.cpp` pinned at
    6fae9291) are rebuilt by `.github/workflows/build-engine.yml` on every
    `engine-v*` tag and attested via `actions/attest-build-provenance`.
  - CUDA: the full 45-DLL accelerator pack (CUDA 12.4.1, cubins for
    sm_86/89/90 + PTX) is rebuilt by the `build-cuda-pack` job with the
    same attestation, and ships as the versioned Release asset
    `yache-cuda-windows-x64.zip` of this release.
- The CUDA pack download URL moved from the moving `cuda-pack-v1` tag to
  this release's versioned asset (`releases/download/v0.1.1/…`), and the
  pinned SHA-256 now matches the CI-built pack byte for byte; the old
  `cuda-pack-v1` release stays available for installs made before 0.1.1.
- Worker/child processes no longer inherit provider secrets: the engine
  launcher strips every `*KEY*/*TOKEN*/*SECRET*/*PASSWORD*`-style variable
  from the environment it hands to compute children.
- The plugin-catalog entry now registers `attested_binaries`, and the
  unneeded `catalog_self_updater_allowlist.json` row was dropped.
- Documentation: README gained a Build provenance section documenting the
  CI chain end to end; `docs/engine-provenance.md` now records the v0.1.1
  pack pin (run 45101468558, multi-arch kernels) and the versioned-asset
  policy.

## 0.1.0 — first public release (2026-11-19; rebuilt 2026-11-22 after catalog review #158052)

### Review rebuild (2026-11-22)
- Engine DLLs are now built from source in this repository: the exact
  upstream `qwentts.cpp` sources (pinned at 6fae92914045cd83364d2845ceaa
  0f7969727319, including its ggml submodule) are vendored under
  `third_party/qwentts.cpp/`, and `.github/workflows/build-engine.yml`
  rebuilds the four DLLs on every `engine-v*` tag and publishes SLSA build
  provenance (`attested_binaries` in the plugin-catalog entry). The four
  DLLs under `vendor/qwentts_cpp/lib/` are fresh builds from that tree.
- Dropped the vendored `libsndfile` payload (`vendor/soundfile.py`,
  `vendor/_soundfile.py`, `vendor/_soundfile_data/`,
  `vendor/soundfile-0.14.0.dist-info`): the host already ships
  `soundfile`, so the plugin now uses the host's copy instead of bundling
  an unverified DLL.
- The CUDA accelerator pack is now a **versioned release asset** with its
  SHA-256 and exact byte size pinned in source (no runtime trust in a
  same-origin metadata file); third-party GitHub mirrors
  (gh-proxy.com / ghfast.top) were removed in favor of github.com only,
  and the pack itself is now CI-built from the same in-tree sources with
  SLSA attestation (`build-cuda-pack` job).
- The download-throughput probe no longer disables TLS certificate
  verification — every HTTPS path in the plugin verifies certificates.
- `HERMES_HOME` resolution prefers the host's canonical
  `hermes_constants.get_hermes_home()` (profile-aware), with the
  env-var / platform-default chain kept only as a fallback for the
  standalone engine venv.

### Original release notes

- Voice cloning TTS on Qwen3-TTS 1.7B: fully local, zero cloud, zero API
  keys; any-reference voice cloning with your own recorded timbres.
- Time and number read-aloud follows each sentence's own language: "Call me at
  9:05" is spoken as natural English ("nine-oh-five"), while "明天 8:03 开会" is
  spoken as natural Chinese (八点零三分). Dates, durations and units normalize the
  same way, and English sentences stay fully English on time words.
- Speech recognition moved onto its own legs: the engine lives in
  `<HERMES_HOME>/stt/.venv`, built on demand by the panel with a live
  progress bar, so official Hermes upgrades can no longer take
  faster-whisper down with them.
- STT model weights download wizard: device-matched default tier
  (large-v3 on NVIDIA CUDA, medium on CPU), live size estimate,
  mirror-first source choice, resumable downloads.
- GPU accelerator pack: one-click CUDA 13 runtime download (~720 MB)
  for NVIDIA-only machines, gated server-side and delivered as a
  GitHub Release asset, pinned by SHA-256 in source.
- Read-aloud wake word on the official built-in sherpa-onnx KWS
  engine only; stop-phrase and wake-session editors persist to the
  official config keys.
- Read-aloud self-echo guard: fail-soft read of host state keeps the
  detector from ignoring its own TTS audio mid-answer.
