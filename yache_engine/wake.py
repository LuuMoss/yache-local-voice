"""Wake-word Chinese-compatibility layer (installed at plugin registration).

The host's official sherpa-onnx KWS engine (``speech/wake_word/engines.py``)
tokenizes the wake phrase with ``tokens_type="bpe"`` plus a ``bpe.model``
file. The newer k2-fsa KWS models -- the Chinese ``wenetspeech`` line and the
newer bilingual ``zh-en`` line -- ship pinyin/phone vocabularies and *no*
``bpe.model``, so building the engine for a Chinese phrase raises
``File not exists ... bpe.model`` and the wake word stays silent.

The in-tree remedy is an auto-detect patch to ``engines.py``, but that file
lives in the hermes-agent git tree and every official upgrade stashes local
edits away with it. This module makes the *plugin* carry the remedy instead:
it wraps ``sherpa_onnx.text2token`` so that a bpe request whose ``bpe.model``
is absent transparently falls back to ``ppinyin``. The plugin directory is
never touched by the updater, so the wrapper is re-installed on every gateway
start and the Chinese wake word survives official upgrades.

Fail-open by design: if ``sherpa_onnx`` cannot be imported, or wrapping fails
for any reason, ``install()`` simply returns False and the host keeps its
stock behaviour (the in-tree ``engines.py`` patch, when present, still
applies as a second layer).
"""
from __future__ import annotations

import os


def install() -> bool:
    """Wrap ``sherpa_onnx.text2token`` with the ppinyin fallback.

    Idempotent: a second call detects the wrapper already in place and leaves
    it untouched. Returns True when the fallback is active afterwards, False
    when sherpa_onnx is unavailable or the wrap could not be applied.
    """
    try:
        import sherpa_onnx
    except Exception:
        return False

    original = getattr(sherpa_onnx, "text2token", None)
    if original is None:
        return False
    if getattr(original, "_yache_ppinyin_fallback", False):
        return True  # already wrapped by an earlier load

    def _text2token(texts, **kwargs):
        # The official engine asks for bpe tokenization and hands us the
        # bpe.model path. Newer zh / zh-en models ship no bpe.model -- when it
        # is missing, route the phrase through the pinyin front-end instead.
        if str(kwargs.get("tokens_type", "")).lower() == "bpe":
            bpe_model = kwargs.get("bpe_model")
            if bpe_model and not os.path.exists(str(bpe_model)):
                kwargs = {k: v for k, v in kwargs.items()
                          if k != "bpe_model"}
                kwargs["tokens_type"] = "ppinyin"
        return original(texts, **kwargs)

    _text2token._yache_ppinyin_fallback = True
    sherpa_onnx.text2token = _text2token
    return True