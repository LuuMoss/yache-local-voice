# -*- coding: utf-8 -*-
"""Chinese-first reply mode (owner-approved 2026-12-12).

One switch — "skip_english" in yache-voice.json, flipped from the TTS
settings panel — drives two halves:

* Generation side (this module): an ``llm_request`` middleware appends a
  Chinese-first reply rule to the system message of every model call while
  the switch is ON. The check runs PER TURN, so flipping the toggle lands
  on the very next reply — no restart, no new session (that is why route B
  was chosen over a system-prompt section).
* TTS side (worker.strip_english): a regex net for the odd leak the model
  still lets through. Same switch, same JSON key.

Default OFF: absent/false/unknown keeps the shipped internationalization
behavior (English is read aloud by the engine's English front-end).

The middleware is fail-open: any error returns None (no change) so a bad
payload can never block a reply.
"""
from __future__ import annotations

import logging

try:
    from yache_engine import paths as _p
except ImportError:  # package-relative fallback
    from . import paths as _p

logger = logging.getLogger("yache.zh_reply")

# Appended to the last system message. Chinese-first (the local model is
# Qwen3-family, zh-primary); the tiny English tag is for other models.
_RULE = (
    "\n\n[yache 念读语言规则 | reply-language rule]\n"
    "当前 TTS 念读模式 = 中文为主（skip_english 已开启）。从本回合起回复正文遵守：\n"
    "1. 正文以中文为主；英文字母和单词（如 GPU、Python、API）可以出现，念读引擎会照念。\n"
    "2. 网址、文件路径、代码块、命令原文仍然避免：要提及时用中文描述其作用，不贴原文。\n"
    "3. 数字保留阿拉伯数字（引擎念读正常）；百分号与单位用中文写法。\n"
    "4. 只约束回复正文；工具调用参数不受影响。\n"
)


def _inject(messages):
    """Return a new messages list with the rule appended to the LAST
    system message (or inserted at position 0 when there is none).
    Pure function — unit-testable without a gateway."""
    out = list(messages)
    for i in range(len(out) - 1, -1, -1):
        msg = out[i]
        if not isinstance(msg, dict) or msg.get("role") != "system":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            if _RULE.strip() and _RULE.strip() in content:
                return None  # already carries the rule this call
            out[i] = dict(msg, content=content + _RULE)
        elif isinstance(content, list):
            out[i] = dict(msg, content=list(content) + [{"type": "text", "text": _RULE}])
        else:
            out[i] = dict(msg, content=_RULE.strip())
        return out
    out.insert(0, {"role": "system", "content": _RULE.strip()})
    return out


def _middleware(request=None, **_ctx):
    """llm_request middleware. Returns {"request": ...} to replace the
    provider payload, or None to pass through untouched (fail-open)."""
    try:
        if not _p.skip_english_enabled():
            return None
        if not isinstance(request, dict):
            return None
        messages = request.get("messages")
        if not isinstance(messages, list) or not messages:
            return None
        new_messages = _inject(messages)
        if new_messages is None:
            return None
        return {"request": dict(request, messages=new_messages)}
    except Exception:
        logger.debug("zh_reply middleware failed open", exc_info=True)
        return None


def register(ctx) -> None:
    ctx.register_middleware("llm_request", _middleware)
    logger.info("yache zh_reply: llm_request middleware registered "
                "(switch: yache-voice.json skip_english)")
