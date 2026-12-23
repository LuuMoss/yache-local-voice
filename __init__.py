"""yache-local-voice — Yache Voice: one full local voice pipeline plugin.

Bundles the local voice engines into a single plugin:

- TTS   : Qwen3-TTS 1.7B (ggml ``qwen.dll``), zero-disk streaming PCM,
          fully offline, VRAM released after every playback. The TTS
          provider name stays ``qwen3-tts`` for host-config compatibility.
- STT   : local faster-whisper (CPU int8), provider ``local-stt``.
- Wake  : detection stays entirely with the host's official built-in
          sherpa-onnx KWS engine (``wake_word.provider: sherpa``); the
          dashboard panel exposes its official settings. An earlier release
          carried a plugin-side Chinese-compatibility shim
          (``yache_engine/wake.py``) that subclassed the host's
          ``_SherpaKwsEngine`` to add a ppinyin fallback; that override was
          retired (catalog rule 9 — no in-place core rebinding) in favour of
          leaving wake detection to Hermes. Chinese wake phrases are
          therefore unsupported until Hermes ships native pinyin
          tokenization (hermes-agent #110087 / #121650 / #124849); English
          phrases work with the stock engine today.

All filesystem paths resolve through ``engine/paths.py``
(env -> data file -> platform default). A missing engine returns control
to the host with a clear message; nothing silently downloads or
substitutes another model.
"""
import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

try:  # absolute-first: one shared module instance (same lesson as video-xray)
    from yache_engine import stt as _stt
    from yache_engine import tts as _tts
    from yache_engine import state as _state
    from yache_engine import zh_reply as _zh
except ImportError:  # package-context fallback (hermes_plugins.<slug>)
    from .yache_engine import stt as _stt
    from .yache_engine import tts as _tts
    from .yache_engine import state as _state
    from .yache_engine import zh_reply as _zh


def _heal_tts_pointer() -> None:
    """Fresh-install self-heal (owner, 2026-11-20).

    The host's read-aloud path routes through ``tts.provider``; on a fresh
    install NOTHING sets that key, so the TTS this plugin registers stays
    "ready but unused" and read-aloud silently falls back to the built-in
    edge engine — the panel then shows 已就绪·未生效 and only the tail
    punctuation gets spoken. Unlike the wake-word bridge there is no
    "save" moment to carry this, so it heals once at plugin registration
    (gateway start): write the pointer ONLY when the key is ABSENT. An
    explicit choice the user made (edge, groq, any other provider) is
    never overwritten. Idempotent: after the first write every later
    start passes straight through.
    """
    try:
        from hermes_cli.config import load_config, save_config
        cfg = load_config() or {}
        tts = cfg.get("tts")
        if isinstance(tts, dict) and "provider" in tts:
            return
        if not isinstance(tts, dict):
            tts = {}
        tts["provider"] = "qwen3-tts"
        cfg["tts"] = tts
        save_config(cfg)
        try:
            from yache_engine import logbox as _lx
            _lx.get_logger().info(
                "tts.provider was unset -> pointed at qwen3-tts (read-aloud route)")
        except Exception:
            pass
    except Exception:
        # never fail registration over a config hiccup; the panel's doctor
        # lamp still tells the user the route is not pointing here
        pass


def _register_impl(ctx) -> None:
    """Register every provider, tool and command hosted by this plugin.

    Provider names are intentionally unchanged from the standalone
    ``qwen3-tts`` / ``local-stt`` plugins, so existing ``config.yaml``
    routing keeps working after the swap. Wake word detection is left
    entirely to the official built-in engine — no core registry writes.
    """
    _tts.register(ctx)   # provider "qwen3-tts" + doctor tool + commands
    _stt.register(ctx)   # provider "local-stt" + status tool + /stt
    _heal_tts_pointer()  # fresh-install route pointer (key absent -> ours)

    # Generation-side Chinese-only reply mode (owner-approved 2026-12-12):
    # llm_request middleware with a per-turn switch check, so flipping the
    # TTS panel toggle lands on the very next reply — no restart needed.
    try:
        _zh.register(ctx)
    except Exception:  # never block registration over this
        try:
            from yache_engine import logbox as _lx
            _lx.get_logger().exception("zh_reply middleware registration FAILED")
        except Exception:
            pass

    # libsndfile setup-time fetch (catalog review 2026-12-23): libsndfile
    # is NOT a committed binary any more — it is fetched from the
    # SHA-256-pinned official soundfile wheel on first need (see
    # yache_engine/libsndfile_setup.py). Fetch early here so the first
    # synthesis never waits on a download; fail-soft — the worker
    # re-attempts at the moment it is needed (worker.py).
    try:
        try:
            from yache_engine import libsndfile_setup as _snd
        except ImportError:
            from .yache_engine import libsndfile_setup as _snd
        if not _snd.ensure_libsndfile():
            try:
                from yache_engine import logbox as _lx
                _lx.get_logger().warning(
                    "libsndfile fetch failed at registration — it will be "
                    "retried when the TTS worker first loads")
            except Exception:
                pass
    except Exception:
        try:
            from yache_engine import logbox as _lx
            _lx.get_logger().exception("libsndfile setup FAILED")
        except Exception:
            pass

    # Visible to the web half (dashboard/api.py) via the shared
    # engine.state module — feeds /health and the doctor "plugin" lamp.
    _state.mark_registered(
        tts="qwen3-tts", stt="local-stt", wake="sherpa (official built-in)",
        version="0.2.0",
    )


def register(ctx) -> None:
    """Public entry: log any failure (the host loader swallows tracebacks)
    before re-raising, so the plugin dir keeps its own load diary."""
    try:
        from yache_engine import logbox as _lx
    except Exception:  # even the logger import may fail
        _lx = None
    try:
        _register_impl(ctx)
        if _lx:
            _lx.get_logger().info("agent register OK")
    except Exception:
        if _lx:
            _lx.get_logger().exception("agent register FAILED")
        raise
