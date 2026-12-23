"""Setup-time fetch of ``libsndfile_x64.dll`` (catalog review 2026-12-23).

The catalog should not ship libsndfile as a committed binary blob. Instead
this module fetches it on demand from the **SHA-256-pinned** official
python-soundfile 0.14.0 win_amd64 wheel and drops the DLL into
``vendor/_soundfile_data/`` exactly where the vendored ``soundfile`` stack
expects it (``soundfile.py`` does ``import _soundfile_data`` then
``_ffi.dlopen(<dir>/libsndfile_x64.dll)``).

Provenance contract (mirrors the ``verify-soundfile`` CI job):

* wheel URL  — pinned, official PyPI ``files.pythonhosted.org`` path
* wheel SHA  — ``299491d3...78453e`` (SHA-256 of the whole .whl)
* the DLL is only written after the wheel's SHA-256 verifies, so a
  corrupted / substituted download can never land.

``ensure_libsndfile()`` is idempotent and fail-soft:

* DLL already present (size > 0)  -> instant no-op, ``True``
* download / verify / extract ok  -> ``True``
* every leg failed                -> ``False`` (never raises)

It is called from two places:

* ``__init__.py`` registration  — fetch early so the first synthesis never
  waits on a download (fail-soft: registration must not block on network).
* ``worker.py`` right before ``from faster_qwen3_tts import ...`` — the
  last line of defence for a fresh/offline-first-start install; the worker
  process re-attempts the fetch at the moment it is actually needed.

Two legs (PyPI primary, Tsinghua mirror fallback) so the download survives
mainland-network flakiness; both are checked against the SAME pinned SHA,
so the mirror can never substitute different bytes.
"""
from __future__ import annotations

import hashlib
import os
import sys
import tempfile
import urllib.request
import zipfile

# --- pinned provenance (keep byte-identical to .github/workflows/
#     build-engine.yml :: verify-soundfile) -------------------------------
_WHEEL_PATH = (
    "packages/ed/97/b39c18ac1df45e755ca22b8b00e872929da5d107998a207a5e4ac831bfda/"
    "soundfile-0.14.0-py2.py3-none-win_amd64.whl"
)
_WHEEL_URLS = (
    "https://files.pythonhosted.org/" + _WHEEL_PATH,          # primary (PyPI)
    "https://pypi.tuna.tsinghua.edu.cn/" + _WHEEL_PATH,       # CN mirror
)
_WHEEL_SHA256 = "299491d3499460fb1b74bb4bd78b57ffc2d243a5fafa7b6ec1b264875c78453e"
_DLL_MEMBER = "_soundfile_data/libsndfile_x64.dll"   # path inside the wheel
_DLL_NAME = "libsndfile_x64.dll"
_TIMEOUT = 60          # seconds per read (wheel is ~2 MB, slow CN links ok)
_RETRIES = 2           # attempts per leg


def _target_path() -> str:
    """Absolute path of vendor/_soundfile_data/libsndfile_x64.dll.

    Resolved from this file's own location (yache_engine/ -> ../vendor/...),
    the same layout ``paths.py`` uses for the vendored engine trees.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.normpath(
        os.path.join(here, os.pardir, "vendor", "_soundfile_data", _DLL_NAME)
    )


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dest: str) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "yache-local-voice"})
    with urllib.request.urlopen(req, timeout=_TIMEOUT) as r, open(dest, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)


def ensure_libsndfile(log=None) -> bool:
    """Make sure ``libsndfile_x64.dll`` is present; fetch it if not.

    Returns ``True`` when the DLL is in place afterwards (already there, or
    freshly fetched + SHA-verified). ``False`` when every leg failed — the
    caller stays in control (the subsequent ``import soundfile`` will raise
    its own clear OSError in that case). Never raises.
    """
    if log is None:
        def log(msg):
            print(f"[yache-voice] {msg}", file=sys.stderr, flush=True)

    target = _target_path()
    try:
        if os.path.isfile(target) and os.path.getsize(target) > 0:
            return True  # fast path: already vendored / previously fetched
    except OSError:
        pass

    log(f"libsndfile missing -> fetching SHA-pinned soundfile wheel")
    tmpdir = tempfile.mkdtemp(prefix="yache-sndfile-")
    wheel = os.path.join(tmpdir, "soundfile.whl")
    try:
        for url in _WHEEL_URLS:
            ok = False
            for attempt in range(1, _RETRIES + 1):
                try:
                    _download(url, wheel)
                    ok = True
                    break
                except Exception as exc:  # noqa: BLE001 — leg-level failover
                    log(f"  leg {url.split('/')[2]} attempt {attempt} failed: {exc}")
            if not ok:
                continue
            # SHA gate: never trust bytes we have not verified.
            got = _sha256_file(wheel)
            if got != _WHEEL_SHA256:
                log(f"  wheel SHA mismatch ({got[:16]}... != {_WHEEL_SHA256[:16]}...) — discarding")
                continue
            # Extract just the DLL, write atomically.
            with zipfile.ZipFile(wheel) as z:
                with z.open(_DLL_MEMBER) as src, open(wheel + ".dll", "wb") as out:
                    while True:
                        chunk = src.read(1 << 20)
                        if not chunk:
                            break
                        out.write(chunk)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            os.replace(wheel + ".dll", target)  # atomic on same volume
            log(f"  libsndfile fetched + SHA-verified -> {target}")
            return True
        log("  every wheel leg failed — libsndfile not placed")
        return False
    except Exception as exc:  # noqa: BLE001 — never break the caller
        log(f"  ensure_libsndfile error: {exc}")
        return False
    finally:
        try:
            if os.path.isfile(wheel):
                os.remove(wheel)
            os.rmdir(tmpdir)
        except OSError:
            pass