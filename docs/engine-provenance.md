# Engine binary provenance

The plugin ships four native DLLs at `vendor/qwentts_cpp/lib/`:

| File        | Built from                                   |
| ----------- | -------------------------------------------- |
| `qwen.dll`  | `third_party/qwentts.cpp/` @ `6fae92914045cd83364d2845ceaa0f7969727319` |
| `ggml.dll`  | (same tree, including its `ggml/` submodule at `40e16e4a814f7fe851a0c486fb9e8c722e957830`) |
| `ggml-base.dll` |                                            |
| `ggml-cpu.dll`  |                                            |

## How they are built

`.github/workflows/build-engine.yml` runs on `windows-latest`:

1. Installs pinned CMake 4.4.5 + Ninja from PyPI (the MSVC-bundled
   `cmake 3.31.6-msvc6` crashes with `STATUS_STACK_BUFFER_OVERRUN` during
   ggml's ASM compiler ABI detection).
2. Configures `third_party/qwentts.cpp/` with `QWEN_SHARED=ON`,
   `GGML_NATIVE=OFF`, and injects the pinned revision/date through the
   `QT_REVISION` / `QT_DATE` cache variables (the single fork patch in
   `third_party/qwentts.cpp/tools/version.cmake` teaches the build system
   to take them from the cache, and falls back to the pinned constants for
   tarball builds — the `qt_version()` handshake stays byte-identical to
   an upstream git build).
3. Builds the `qwen` target and runs a sanity check: it loads the fresh
   `qwen.dll` and asserts `qt_version()` reports the pinned revision.
4. Uploads the fresh build as a workflow artifact (transparency) and emits
   **SLSA build provenance** for the four vendored DLLs via
   `actions/attest-build-provenance@v2`.

The plugin-catalog entry lists these files under `attested_binaries` with
`attestations: github`, so Hermes Desktop and the catalog tooling can
verify each DLL's origin before installing.

## Verify it yourself

```bash
gh attestation verify vendor/qwentts_cpp/lib/qwen.dll \
    --repo LuuMoss/yache-local-voice \
    --source-digest <release-commit-sha> \
    --predicate-type https://slsa.dev/provenance/v1
```

## Rebuilding by hand (Windows)

```bat
cmake -S third_party\qwentts.cpp -B build -A x64 ^
      -DQWEN_SHARED=ON -DGGML_NATIVE=OFF ^
      -DQT_REVISION=6fae92914045cd83364d2845ceaa0f7969727319 -DQT_DATE=2026-09-28
cmake --build build --config Release --target qwen
```

Use CMake >= 4.0 (e.g. `pip install cmake`). Outputs land in `build\Release\`.

## What is *not* attested here

- `ggml-cuda.dll` and the CUDA runtime DLLs — GPU users download the
  accelerator pack (`yache-cuda-windows-x64.zip`) from this repository's
  Releases; its checksum is pinned in `dashboard/download.py`.

## libsndfile (the fifth vendored binary)

`vendor/_soundfile_data/libsndfile_x64.dll` re-entered the tree in 0.1.6:
the self-contained release layout ships its own `soundfile` stack because
the desktop worker's Python carries zero third-party packages, and the
stack must be able to load its own libsndfile.

Provenance (0.1.9, catalog review): the DLL is **byte-identical** to the
libsndfile payload of the official `soundfile-0.14.0-py2.py3-none-win_amd64`
wheel on PyPI. The `verify-soundfile` CI job in `build-engine.yml`
downloads that wheel (exact URL + SHA-256 `299491d3…453e` pinned in the
workflow), byte-compares the whole vendored stack against it, and only
then emits an SLSA attestation for the DLL; the catalog entry lists it
under `attested_binaries`. `soundfile.py`, `_soundfile.py` and `COPYING`
match the same wheel byte-for-byte; `_soundfile_data/__init__.py` is a
one-line import shim (LF-normalized by git).

```bash
gh attestation verify vendor/_soundfile_data/libsndfile_x64.dll \
    --repo LuuMoss/yache-local-voice \
    --source-digest <release-commit-sha> \
    --predicate-type https://slsa.dev/provenance/v1
```

## The CUDA accelerator pack

GPU users get `yache-cuda-windows-x64.zip` (downloaded by the panel's
one-click installer).  The `build-cuda-pack` CI job builds the same
engine sources with `-DGGML_CUDA=ON` on the same runner, then bundles
the five engine DLLs together with three NVIDIA redistributables
(`cudart64_12.dll`, `cublas64_12.dll`, `cublasLt64_12.dll`) copied
verbatim from the CUDA 12.x toolkit.  The whole zip is attested the
same way:

```bash
gh attestation verify yache-cuda-windows-x64.zip \
  --repo LuuMoss/yache-local-voice \
  --predicate-type https://slsa.dev/provenance/v1
```

`dashboard/download.py` pins this asset by release tag, SHA-256 and
exact byte size in source, so a tampered relay cannot sneak a different
payload through.

As of 0.1.1 the pack graduated from a moving tag to a **versioned
Release asset**: every plugin release ships its pack alongside it.  The
v0.1.1 pin is Actions run 45101468558 — 768,440,698 bytes, SHA-256
`1ca320a5…1d36` — and the pack now embeds engine kernels for sm_86,
sm_89 and sm_90 plus PTX, so RTX 30/40/50-class cards share one pack.
Packs from older tags stay downloadable and keep working, but fresh
installs always get the versioned, attested pack.
