#!/usr/bin/env python3
"""Qwen3-TTS 1.7B engine worker for the Yache Voice plugin.

Runs under the *engine* venv interpreter as a standalone child process
spawned by ``tts.py`` (main path: ``python worker.py --server``), but can
also be imported / invoked directly for debugging:

1. Server mode (main path — streaming PCM over stdio, zero disk):
   python worker.py --server
   stdin : {"text": "...", "id": N}
   stdout: {"type": "pcm", "id": N, "sample_rate": 24000, "data": "<b64 int16>"}
           {"type": "done", "id": N}
   Model is loaded lazily and RELEASED after every request (VRAM goes back
   to the main LLM); the process self-exits after an idle timeout.

2. Preview mode (dashboard draft test):
   python worker.py --preview   with env VA_VOICE_JSON = full draft spec JSON
   stdin : {"text": "<preview sentence>"}
   stdout: READY, then one result JSON line
           {"ok": true, "wav_b64": "...", "sample_rate": 24000, "seconds": N}
           {"ok": false, "error": "<the engine's original error>"}
   Nothing is ever written to disk; the wav is assembled in memory.

3. Inline mode (debug): ``synthesize("text")`` plays via sounddevice.

The voice is a *spec*: variant (base/customvoice/voicedesign) + quantization
file + hardware backend + kind payload (reference audio / built-in speaker
name / design description). Spec sources, highest first: env VA_VOICE_JSON
(the panel's draft), then QWEN3_TTS_VOICE resolved through
voices/registry.json. One resolution source (yache_voice scanner, GGUF
metadata verified) so panel and service can never disagree about which
model file actually loads. Device "cuda" load/generate failures retry once
on the CPU backend and *stick* for this process (no flapping); if CPU fails
too, the original engine error surfaces (official degrade).

All filesystem paths resolve through ``paths.py`` (env -> data file ->
platform default); never a personal absolute path.
"""
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
import re
import subprocess
import sys
import time
import json
import base64
import threading
import queue as _q
import gc

# Path resolution must work in all three load modes: run as a script under
# the engine venv (sys.path[0]=this dir), imported as engine.worker by the
# agent half, or loaded as a bare module by the web half (dashboard reuses
# cuda_free_mib — pure stdlib, no torch pulled in).
try:
    import paths as _p                              # direct-script mode
except ModuleNotFoundError:
    try:
        from . import paths as _p                   # package mode
    except ImportError:
        import importlib.util as _ilu
        import pathlib as _pl
        _spec = _ilu.spec_from_file_location(
            "yache_voice_paths", str(_pl.Path(__file__).with_name("paths.py")))
        _p = _ilu.module_from_spec(_spec)
        _spec.loader.exec_module(_p)                # external bare-module mode

# Same three-mode dance for the scanner/registry helper (stdlib only).
try:
    import yache_voice as _vz                       # direct-script mode
except ModuleNotFoundError:
    try:
        from . import yache_voice as _vz            # package mode
    except ImportError:
        import importlib.util as _ilu3
        import pathlib as _pl3
        _sp3 = _ilu3.spec_from_file_location(
            "yache_voice", str(_pl3.Path(__file__).with_name("yache_voice.py")))
        _vz = _ilu3.module_from_spec(_sp3)
        _sp3.loader.exec_module(_vz)

# Bilingual user-facing strings: same three-mode load dance as above; a
# standalone debug run outside the plugin tree keeps the Chinese original.
try:
    import i18n as _i18n                              # direct-script mode
except ModuleNotFoundError:
    try:
        from . import i18n as _i18n                   # package mode
    except ImportError:
        try:
            import importlib.util as _ilu5
            import pathlib as _pl5
            _sp5 = _ilu5.spec_from_file_location(
                "yache_voice_i18n", str(_pl5.Path(__file__).with_name("i18n.py")))
            _i18n = _ilu5.module_from_spec(_sp5)
            _sp5.loader.exec_module(_i18n)            # external bare-module mode
        except Exception:
            class _i18n:                              # standalone fallback: zh only
                @staticmethod
                def ui(zh, en):
                    return zh
_ui = _i18n.ui


BASE_DIR = str(_p.tts_base_dir())
TALKER, TOKENIZER = (str(x) for x in _p.model_paths())
TEMPERATURE = float(os.environ.get("QWEN3_TTS_TEMPERATURE", "0.3"))

# Stability knobs (panel: TTS settings -> read-aloud stability tuning).
# Accepted ranges and the production-tuned defaults (11-20 validation:
# temp 0.3 env-tunable, top_p 0.85, repetition_penalty 1.05 -- 1.2 once
# suppressed time words; 1.05 was the 10/10-clean value).
_KNOB_RANGES = {"temperature": (0.05, 2.0),
                "top_p": (0.05, 1.0),
                "repetition_penalty": (1.0, 1.5)}
_KNOB_DEFAULTS = {"top_p": 0.85, "repetition_penalty": 1.05}


def _knob(source, key):
    """Read one stability knob from a spec/config dict: use the value when
    it parses, otherwise the production default; always clamp to range."""
    lo, hi = _KNOB_RANGES[key]
    dflt = TEMPERATURE if key == "temperature" else _KNOB_DEFAULTS[key]
    v = source.get(key) if isinstance(source, dict) else None
    try:
        v = float(v)
    except (TypeError, ValueError):
        v = dflt
    return min(max(v, lo), hi)

# ---- Voice registry ----
HERMES_VOICES_DIR = str(_p.voices_dir())


def _resolve_voice_path(p):
    if p.startswith("~/.hermes/"):
        return str(_p.hermes_home() / p[len("~/.hermes/"):])
    return os.path.expanduser(p)

# ---- Text normalization ----
_CN_DIGITS = "零一二三四五六七八九"


def _int_to_cn(n):
    if n == 0: return "零"
    if n < 10: return _CN_DIGITS[n]
    if n < 20: return "十" + (_CN_DIGITS[n % 10] if n % 10 else "")
    if n < 100: return _CN_DIGITS[n // 10] + "十" + (_CN_DIGITS[n % 10] if n % 10 else "")
    if n < 1000:
        s = _CN_DIGITS[n // 100] + "百"
        rem = n % 100
        if rem == 0: return s
        if rem < 10: return s + "零" + _CN_DIGITS[rem]
        return s + _int_to_cn(rem)
    if n < 10000: return _CN_DIGITS[n // 1000] + "千" + (_int_to_cn(n % 1000) if n % 1000 else "")
    if n < 100000000:
        wan = n // 10000; rem = n % 10000
        return _int_to_cn(wan) + "万" + (_int_to_cn(rem) if rem else "")
    return _int_to_cn(n // 100000000) + "亿" + _int_to_cn(n % 100000000)


def _per_digit(s):
    return "".join(_CN_DIGITS[int(c)] for c in s)

_NUM_RE = re.compile(r"\d+(?:\.\d+)?")

# Non-Chinese context gate (2026-11-20, owner: the plugin ships worldwide and
# foreign users read aloud in English). normalize_times/units/numbers INJECT
# hanzi ("12" -> "十二"); inside a latin sentence that breaks the reading — the
# engine pronounces injected hanzi with Chinese phonemes, while Qwen3-TTS's own
# text frontend already reads latin-context digits correctly ("5ms" -> "five
# milliseconds", "2026" -> "twenty twenty-six"). So every numeric rewrite is
# gated on CJK adjacency: only digits whose nearest non-space neighbour on
# either side is a CJK ideograph get spoken in Chinese. Per-digit gating (not
# whole-text language sniffing) is deliberate: mixed prose like "GDP 增长 5.2%"
# is the everyday reality. normalize_symbols is NOT gated — markdown/quotation/
# lone-surrogate scrubbing is script-neutral and protects English too.
_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")


def _cjk_adjacent(text, start, end):
    left = text[:start].rstrip()
    right = text[end:].lstrip()
    return bool((left and _CJK_RE.match(left[-1]))
                or (right and _CJK_RE.match(right[0])))


def normalize_numbers(text):
    def repl(m):
        if not _cjk_adjacent(text, m.start(), m.end()):
            return m.group(0)  # latin neighbourhood: the model reads it itself
        tok = m.group(0)
        if "." in tok:
            int_part, dec_part = tok.split(".", 1)
            return _int_to_cn(int(int_part)) + "点" + _per_digit(dec_part)
        n = int(tok)
        digits = tok.lstrip("0") or "0"
        if 1900 <= n <= 2099 and len(digits) == 4: return _per_digit(digits)
        if re.fullmatch(r"[1-9]0{4,}", digits): return _int_to_cn(n)
        if len(digits) >= 5: return _per_digit(digits)
        return _int_to_cn(n)
    return _NUM_RE.sub(repl, text)

_UNIT_MAP = {"ms": "毫秒", "min": "分钟", "s": "秒", "h": "小时"}
_UNIT_RE = re.compile(r"(\d+)(ms|min|s|h)(?![a-zA-Z])")


def normalize_units(text):
    def repl(m):
        if not _cjk_adjacent(text, m.start(), m.end()):
            return m.group(0)  # "took 5ms" stays latin for the English frontend
        return m.group(1) + _UNIT_MAP[m.group(2)]
    return _UNIT_RE.sub(repl, text)

_TIME_RE = re.compile(r"\b(\d{1,2}):(\d{2})\b(?::(\d{2})\b)?")


def _hour_cn(h):
    if h < 10: return _CN_DIGITS[h]
    if h < 20: return "十" + (_CN_DIGITS[h % 10] if h % 10 else "")
    return _CN_DIGITS[h // 10] + "十" + (_CN_DIGITS[h % 10] if h % 10 else "")


# Latin-context time spelling (2026-11-20 international fix): the engine has
# no English text normalization of its own, and whisper-verified A/B against
# R2T2 (Chinese-lean ASR) proved the digit form "4:45" gets read with Chinese
# syllables even under an explicit English language tag ("It is 四四級五
# a.m."), while plain latin digits ("13 test cases", "a.m.") read as English
# fine. So times must be spelled into English WORDS before synthesis.
_EN_ONES = ("zero one two three four five six seven eight nine ten eleven "
            "twelve thirteen fourteen fifteen sixteen seventeen eighteen "
            "nineteen").split()
_EN_TENS = {2: "twenty", 3: "thirty", 4: "forty", 5: "fifty"}


def _en_num59(n):
    if n < 20:
        return _EN_ONES[n]
    t, r = divmod(n, 10)
    return _EN_TENS[t] + ("-" + _EN_ONES[r] if r else "")


def _time_en(h, mm, ss):
    if mm == 0 and ss in (None, 0):
        return _en_num59(h) + " o'clock"
    # 11-20 主人亲耳终审: "oh five" 念成汉字(穿帮)、裸 "o five" 念对英文——白名单只留 o。
    s = _en_num59(h) + (" o " if 0 < mm < 10 else " ") + _en_num59(mm)
    if ss:
        s += " " + _en_num59(ss)
    return s


def normalize_times(text):
    def repl(m):
        h, mm = int(m.group(1)), int(m.group(2))
        ss = int(m.group(3)) if m.group(3) else None
        if not (0 <= h <= 23 and 0 <= mm <= 59) or (ss is not None and not 0 <= ss <= 59):
            return m.group(0)
        if not _cjk_adjacent(text, m.start(), m.end()):
            return _time_en(h, mm, ss)  # "at 12:30 pm" -> "twelve thirty pm"
        s = _hour_cn(h) + "点"
        if mm == 0:
            s += "零分" if ss else "整"
        else:
            s += _int_to_cn(mm) + "分"
        if ss is not None and ss != 0: s += _int_to_cn(ss) + "秒"
        return s
    return _TIME_RE.sub(repl, text)

# A lone UTF-16 surrogate cannot be encoded to UTF-8 on its own and would
# crash synthesis at the encode step (surrogates not allowed); properly
# paired astral chars (emoji etc.) fall outside the \ud800-\udfff single-codepoint range and are never stripped by mistake.
_LONE_SURROGATE_RE = re.compile('[\ud800-\udfff]')


def normalize_symbols(text):
    text = _LONE_SURROGATE_RE.sub("", text)
    text = re.sub(r"—{2,}", "，", text)
    text = re.sub(r"–{2,}", "，", text)
    text = re.sub(r"[~～]+", "", text)
    text = re.sub(r"[/|]+", "，", text)
    text = re.sub(r"[（(【\[]", "，", text)
    text = re.sub(r"[）)】\]]", "，", text)
    text = re.sub(r"[*_`#+>]+", "", text)
    text = re.sub(r'["""\u2018\u2019\u300c\u300d\u300e\u300f]', "", text)
    text = re.sub(r"，{2,}", "，", text)
    text = re.sub(r"^[，\s]+", "", text)
    return text.strip()

# ---- Voice spec resolution (single source; shared with the dashboard) ----
_scan_cache = {}
_scan_lock = threading.Lock()


def _scan_cached(mdir):
    with _scan_lock:
        r = _scan_cache.get(mdir)
    if r is None:
        r = _vz.scan_models_dir(mdir)
        with _scan_lock:
            _scan_cache[mdir] = r
    return r


# ---------------------------------------------------------------------------
# Chinese-only reply safety net (owner-approved 2026-12-12, switch:
# yache-voice.json "skip_english"). The generation side (zh_reply
# middleware) already asks the model for pure Chinese; this is the TTS-side
# net for the odd leak: strip URLs, paths, file names and Latin word runs,
# keep CJK / digits / CJK punctuation. Empty results are caught by the
# callers' existing empty checks. Digits survive on purpose: the
# normalize_* chain above already handled CJK-adjacent numbers, and the
# engine reads bare digits fine in either language.
# ---------------------------------------------------------------------------

_ZH_STRIP_URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_ZH_STRIP_PATH = re.compile(
    r"[^\s\uff0c\u3002\uff1b\uff1a\u3001\uff01\uff1f\u2026\uff08\uff09\u300a\u300b\"'\u201c\u201d\u2018\u2019]*[\\/][^\s\uff0c\u3002\uff1b\uff1a\u3001\uff01\uff1f\u2026\uff08\uff09\u300a\u300b\"'\u201c\u201d\u2018\u2019]*")
_ZH_STRIP_FILE = re.compile(r"[A-Za-z][A-Za-z0-9_\-]*\.[A-Za-z][A-Za-z0-9_\-]*")
_ZH_STRIP_WORD = re.compile(r"[A-Za-z][A-Za-z0-9'\u2019\-]*")
_ZH_EMPTY_BRACKETS = re.compile(
    r"[\uff08(\[\{\u3010\u300a][\s\uff0c\u3001\u00b7\u2026\-]*[)\uff09\]}\u3011\u300b]")
_ZH_DUP_PUNCT = re.compile(
    r"([\uff0c\u3002\uff1b\uff1a\u3001\uff01\uff1f\u2026])[\uff0c\u3002\uff1b\uff1a\u3001\uff01\uff1f\u2026\s]*\1")


def strip_english(text):
    """Remove Latin-script speech from text (Chinese-only mode net).

    Order matters: URLs/paths first (they carry slashes and dots), then
    file names with extensions. Bare Latin word runs are KEPT (2026-12-23)
    so English letters/words get read aloud. Cleanup collapses the
    punctuation holes the removals leave behind. CJK, digits and CJK
    punctuation survive untouched.
    """
    out = _ZH_STRIP_URL.sub(" ", text or "")
    out = _ZH_STRIP_PATH.sub(" ", out)
    out = _ZH_STRIP_FILE.sub(" ", out)
    # 2026-12-23 loosened per owner: bare Latin word runs are NO LONGER
    # stripped, so English letters/words get read aloud. Only URL/path/filename
    # are still stripped. _ZH_STRIP_WORD definition kept for a possible revert.
    out = _ZH_EMPTY_BRACKETS.sub("", out)
    out = re.sub(r"[ \t]{2,}", " ", out)
    out = _ZH_DUP_PUNCT.sub(r"\1", out)
    return out.strip()


# 多音字纠音（196 条，承自小米 OmniVoice 时代主人逐条纠正的库；载体从
# 「大写拼音+调号」换成 Qwen3-TTS 实测认的「小写带调拼音」——12-10 E:\tmp\poly_probe
# 实测：大写 CHONG2 被当字母念（时长 +56%），小写 chóng 正常）。
# 顺序敏感：必须排在 normalize_numbers 之后——数字归一化会造出「三十八行」这类词，
# 先成形再纠音。表内长词在前、单字兜底在后（自上而下 replace）。
# ---------------------------------------------------------------------------

# 12-12 原样移植到 Hermes 端 worker.py（DSH dsh_worker.py 仍是母本，
# 两边同步改；插入位置=strip_english 门闸之后，见各合成链）。
_POLYPHONES = [
        ("三十八行", "三十八háng"),
        ("长上下文", "cháng上下文"),
        ("代码行", "代码háng"),
        ("第三行", "第三háng"),
        ("第二行", "第二háng"),
        ("长任务", "cháng任务"),
        ("长文件", "cháng文件"),
        ("长直", "cháng直"),
        ("一行", "一háng"),
        ("三行", "三háng"),
        ("两行", "两háng"),
        ("进行", "进xíng"),
        ("并行", "并xíng"),
        ("行为", "xíng为"),
        ("行动", "xíng动"),
        ("重估", "chóng估"),
        ("重做", "chóng做"),
        ("重写", "chóng写"),
        ("重放", "chóng放"),
        ("重来", "chóng来"),
        ("重构", "chóng构"),
        ("重样", "chóng样"),
        ("重算", "chóng算"),
        ("重编译", "chóng编译"),
        ("重编", "chóng编"),
        # 重装二声只保留具体组合(重装系统/重装软件等,见下方"重装"区);
        # 裸"重装"(军事重装旅/重装合成旅)须落到 ZHONG4 四声兜底, 故不在此加裸"重装"
        ("重核", "chóng核"),
        ("重试", "chóng试"),
        ("重跑", "chóng跑"),
        ("重拉", "chóng拉"),
        ("这行", "这háng"),
        # 口语里"行"读 xíng(可以/能干/动作)的常用短语,须排在通用"行→HANG2"之前优先匹配;
        # 写法:把"行"字本身替换成 XING2(别保留裸"行"字,否则被通用规则二次读成 háng)
        ("行不行", "xíng不xíng"),
        ("就行", "就xíng"),
        ("不行", "不xíng"),
        ("得行", "得xíng"),
        ("都行", "都xíng"),
        ("行吧", "xíng吧"),
        ("行吗", "xíng吗"),
        ("不太行", "不太xíng"),  # 09-21 主人纠正: 不太行(=不太可以)的"行"=xíng二声
        ("行不", "xíng不"),  # 09-30 主人纠正: "行不?"(=行不行,可以/能干)的"行"=xíng二声
        # 补充(09-17 主人纠正): 去重=chóng、运行=xíng; 须排在通用"行→HANG2"兜底之前
        ("去重", "去chóng"),
        ("运行", "运xíng"),
        # 补充(09-18 主人纠正): 上行/下行=xíng(股市涨跌方向), 须排在通用"行→HANG2"兜底之前
        ("上行", "上xíng"),
        ("下行", "下xíng"),
        # 补充(09-20 主人纠正): 可行/执行=xíng(可行性/执行=动作义), 须排在通用"行→HANG2"兜底之前
        ("可行", "可xíng"),
        ("执行", "执xíng"),
        # 补充(09-20 排查高频多音字,OmniVoice 易错):
        #   应用=应yìng四声 / 处理=处chǔ三声 / 调试·调整·调节=调tiáo二声
        #   更新·更换=更gēng一声 / 间隔=间jiàn四声
        ("应用", "yìng用"),
        ("处理", "chǔ理"),
        ("调试", "tiáo试"),
        ("调整", "tiáo整"),
        ("调节", "tiáo节"),
        ("更新", "gēng新"),
        ("更换", "gēng换"),
        ("间隔", "jiàn隔"),
        ("重新", "chóng新"),
        ("重建", "chóng建"),  # 09-21 主人纠正: 重建(再建一次)=chóng二声
        ("重测", "chóng测"),  # 09-21 主人纠正: 重测(再测一次)=chóng二声
        ("重组", "chóng组"),  # 09-22 主人纠正: 重组(重新组合)=chóng二声
        ("重启", "chóng启"),
        ("重编译", "chóng编译"),  # 09-22 主人纠正: 重编译(再编译一次)=chóng二声
        ("重下", "chóng下"),  # 09-22 主人纠正: 重下(重新下载)=chóng二声
        ("重进", "chóng进"),
        ("重考", "chóng考"),
        ("重庆", "chóng庆"),
        ("重温", "chóng温"),
        ("重燃", "chóng燃"),
        ("重头", "chóng头"),
        ("重配", "chóng配"),
        ("重拍", "chóng拍"),
        ("重安", "chóng安"),
        ("重生", "chóng生"),
        ("重设", "chóng设"),
        ("重叠", "chóng叠"),
        ("双重", "双chóng"),
        ("多重", "多chóng"),
        ("重读", "chóng读"),
        ("重返", "chóng返"),
        ("重逢", "chóng逢"),
        ("重合", "chóng合"),
        ("重回", "chóng回"),
        ("重了", "chóng了"),
        ("重练", "chóng练"),
        ("重置", "chóng置"),
        ("重弄", "chóng弄"),
        ("重名", "chóng名"),
        ("重买", "chóng买"),
        ("重播", "chóng播"),
        ("重报", "chóng报"),

        ("重复", "chóng复"),
        ("调研", "diào研"),
        # 量: 成交量/放量/量能/缩量 = liàng四声(股票高频,OmniVoice 易读 liáng);
        # 播报里 liáng(测量/量体温)极少, 单字兜底安全
        ("量", "liàng"),
        # 重装: 词级歧义——"重装系统/重装软件"(重新安装)= chóng二声, 须排在单字兜底之前;
        # 军事"重装旅/重装合成旅"等无专门条目 → 落到下面"重"ZHONG4兜底 = 四声, 正确
        ("重装系统", "chóng装系统"),
        ("重装软件", "chóng装软件"),
        ("重装驱动", "chóng装驱动"),
        ("重装电脑", "chóng装电脑"),
        # 09-23 主人纠正: 军事"重装旅/重装合成旅"=重型装备旅, "重"读 zhòng四声,
        # 必须排在裸"重装"二声之前(顺序replace长词先吃), 否则被裸"重装"吃成二声。
        ("重装合成旅", "zhòng装合成旅"),
        ("重装旅", "zhòng装旅"),
        # 09-23 主人纠正: 裸"重装/重抓/重定向"读 chóng二声(重新安装/重新抓取/重新定向),
        # 编程/股票语境里"重装"几乎都是 reinstall。
        ("重装", "chóng装"),
        ("重抓", "chóng抓"),
        ("重定向", "chóng定向"),
        # 重: zhòng 四声 = 重要/重量/严重/尊重/重装部队 (OmniVoice 易误读 zhǒng 三声)
        ("重发", "chóng发"),
        ("重连", "chóng连"),
        ("重开", "chóng开"),
        # 补充(09-21 主人纠正): 重开=chóng二声(重新开启)
        ("重载", "chóng载"),
        # ===== 09-22 主人补充: "行/形/刑"读 xing 二声的常见词(91个) =====
        ("穿行", "穿xíng"),
        ("践行", "践xíng"),
        ("实行", "实xíng"),
        ("试行", "试xíng"),
        ("施行", "施xíng"),
        ("直行", "直xíng"),
        ("之行", "之xíng"),
        ("无形", "无xíng"),
        ("强行", "强xíng"),
        ("情形", "情xíng"),
        ("恶行", "恶xíng"),
        ("同行", "同xíng"),
        ("通行", "通xíng"),
        ("推行", "推xíng"),
        ("也行", "也xíng"),
        ("隐形", "隐xíng"),
        ("圆形", "圆xíng"),
        ("我行", "我xíng"),
        ("平行", "平xíng"),
        ("品行", "品xíng"),
        ("爬行", "爬xíng"),
        ("阿行", "阿xíng"),
        ("飞行", "飞xíng"),
        ("发型", "发xíng"),
        ("方形", "方xíng"),
        ("发行", "发xíng"),
        ("放行", "放xíng"),
        ("风行", "风xíng"),
        ("奉行", "奉xíng"),
        ("更行", "更xíng"),
        ("还行", "还xíng"),
        ("弧形", "弧xíng"),
        ("环形", "环xíng"),
        ("航行", "航xíng"),
        ("横行", "横xíng"),
        ("举行", "举xíng"),
        ("矩形", "矩xíng"),
        ("畸形", "畸xíng"),
        ("看行", "看xíng"),
        ("开行", "开xíng"),
        ("廓形", "廓xíng"),
        ("苦行", "苦xíng"),
        ("快行", "快xíng"),
        ("刊行", "刊xíng"),
        ("流行", "流xíng"),
        ("旅行", "旅xíng"),
        ("履行", "履xíng"),
        ("另行", "另xíng"),
        ("例行", "例xíng"),
        ("力行", "力xíng"),
        ("乐行", "乐xíng"),
        ("陆行", "陆xíng"),
        ("龙行", "龙xíng"),
        ("立行", "立xíng"),
        ("厉行", "厉xíng"),
        ("朗行", "朗xíng"),
        ("侣行", "侣xíng"),
        ("真行", "真xíng"),
        ("罪行", "罪xíng"),
        ("暂行", "暂xíng"),
        ("再行", "再xíng"),
        ("字形", "字xíng"),
        ("智行", "智xíng"),
        ("知行", "知xíng"),
        ("现行", "现xíng"),
        ("先行", "先xíng"),
        ("限行", "限xíng"),
        ("修行", "修xíng"),
        ("行行", "xíngxíng"),
        ("行星", "xíng星"),
        ("西行", "西xíng"),
        ("行刑", "xíngxíng"),
        ("才行", "才xíng"),
        ("出行", "出xíng"),
        ("成行", "成xíng"),
        ("操行", "操xíng"),
        ("畅行", "畅xíng"),
        ("串行", "串xíng"),
        ("步行", "步xíng"),
        ("必行", "必xíng"),
        ("北行", "北xíng"),
        ("暴行", "暴xíng"),
        ("跛行", "跛xíng"),
        ("你行", "你xíng"),
        ("能行", "能xíng"),
        ("逆行", "逆xíng"),
        ("难行", "难xíng"),
        ("拟行", "拟xíng"),
        ("年行", "年xíng"),
        ("慢行", "慢xíng"),
        ("迷行", "迷xíng"),
        ("行", "háng"),
        ("重", "zhòng"),  # 09-23: 裸"重"兜底四声(重要/重量/严重/重装旅); 二声组合词已在上方
]


def normalize_polyphones(text):
    for _w, _p in _POLYPHONES:
        text = text.replace(_w, _p)
    return text


def _load_spec():
    """Build the voice spec for this process. VA_VOICE_JSON (panel draft)
    wins; otherwise QWEN3_TTS_VOICE -> voices/registry.json entry, else the
    registry default. Clone registry entries (mode=clone + ref_audio +
    ref_text_file) resolve through normalize_entry."""
    raw = os.environ.get("VA_VOICE_JSON", "").strip()
    if raw:
        try:
            spec = json.loads(raw)
        except ValueError as exc:
            raise ValueError(_ui("VA_VOICE_JSON 不是合法 JSON: %s", "VA_VOICE_JSON is not valid JSON: %s") % exc)
        if not isinstance(spec, dict):
            raise ValueError(_ui("VA_VOICE_JSON 必须是 JSON 对象", "VA_VOICE_JSON must be a JSON object"))
    else:
        # Panel-saved selection (dashboard /voice/save writes "voice" into
        # the plugin data file) sits between the env draft and the
        # registry path, so tts.py needs zero changes to follow the panel.
        try:
            saved = _p.load_data().get("voice")
        except Exception:
            saved = None
        if isinstance(saved, dict) and saved.get("kind"):
            spec = dict(saved)
        else:
            voice_id = os.environ.get("QWEN3_TTS_VOICE", "").strip()
            reg_path = str(_p.voices_registry_path())
            if not os.path.exists(reg_path):
                raise RuntimeError(
                    f"voice registry not found at {reg_path} — enroll a voice first")
            with open(reg_path, encoding="utf-8") as rf:
                reg = json.load(rf)
            voice_id = voice_id or reg.get("default", "")
            entry = (reg.get("voices") or {}).get(voice_id)
            if entry is None:
                available = ", ".join(sorted(reg.get("voices") or {})) or _ui("（空）", "(empty)")
                raise RuntimeError(_ui(
                    f"no usable voice: '{voice_id or '(unset)'}' 不在音色库里 — 可用: {available}（{reg_path}）",
                    f"no usable voice: '{voice_id or '(unset)'}' is not in the voice registry — available: {available} ({reg_path})"))
            spec = dict(_vz.normalize_entry(voice_id, entry))
            spec["name"] = voice_id
    kind = str(spec.get("kind") or spec.get("mode") or "clone").lower()
    spec["kind"] = kind if kind in ("clone", "speaker", "design") else "clone"
    spec.setdefault("variant", "base")
    # model size (0.6b / 1.7b) is the third axis of a build: variant alone
    # no longer identifies a file. "" = unpinned -> _resolve_files keeps the
    # historical default (the biggest quant file on disk wins).
    spec.setdefault("model_size", "")
    spec.setdefault("models_dir", None)
    spec.setdefault("quant", None)
    spec.setdefault("device", None)
    if spec["kind"] == "clone" and not str(spec.get("ref_audio") or "").strip():
        # A bare clone name (what the panel saves) resolves against the
        # voice registry HERE — the single choke point every mode shares,
        # so the server path and the dashboard preview cannot drift apart.
        try:
            reg = _vz.load_registry(str(_p.voices_registry_path())) or {}
        except Exception:
            reg = {}
        voices = reg.get("voices") if isinstance(reg.get("voices"), dict) else {}
        vid = str(spec.get("voice") or "").strip() or str(reg.get("default") or "")
        meta = voices.get(vid)
        norm = _vz.normalize_entry(vid, meta) if isinstance(meta, dict) else None
        if norm is not None:
            spec["voice"] = vid
            spec["name"] = vid
            spec["ref_audio"] = str(norm.get("ref_audio") or "")
            spec["ref_text"] = str(norm.get("ref_text") or "")
    if spec["kind"] == "clone" and spec.get("ref_audio"):
        spec["ref_audio"] = _resolve_voice_path(spec["ref_audio"])
    # Panel synthesis config (dashboard /voice/tts writes quant+device and
    # the stability knobs into the plugin data file) fills a spec's fields
    # when the spec itself does not pin them. "auto" means "no pin" and
    # falls through to the per-request VRAM gate in _resolve_files/_get_model.
    try:
        cfg = _p.load_data().get("tts") or {}
    except Exception:
        cfg = {}
    if spec.get("quant") in (None, ""):
        q = str(cfg.get("quant") or "").strip().lower()
        if q and q != "auto":
            spec["quant"] = q.upper()
    if spec.get("device") in (None, ""):
        d = str(cfg.get("device") or "").strip().lower()
        if d and d != "auto":
            spec["device"] = d
    # Stability knobs: same fill-in semantics -- the saved TTS-settings
    # section is the user's source of truth; a per-request spec pin still
    # wins, and both sides are clamped to the engine's accepted ranges.
    for _k in _KNOB_RANGES:
        spec[_k] = _knob(cfg if spec.get(_k) in (None, "") else spec, _k)
    return spec


def _resolve_files(spec):
    """(talker_path, tokenizer_path, quant) from spec — the scanner walks
    GGUF metadata (never filename guesses) to confirm variant identity.
    The quant menu picks (tier, model_size); an unpinned size keeps the
    pre-size default by taking the scanner's first match, which sorts the
    1.7b build before the 0.6b one. Raises ValueError with human-readable
    text on anything missing."""
    mdir = str(spec.get("models_dir") or BASE_DIR)
    variant = str(spec.get("variant") or "base").lower()
    size = str(spec.get("model_size") or "").strip().lower() or None
    try:
        scan = _scan_cached(mdir)
    except _vz.ScanError as exc:
        raise ValueError(str(exc))
    var = next((v for v in scan["variants"] if v["variant"] == variant), None)
    if var is None:
        have = ", ".join(v["variant"] for v in scan["variants"])
        raise ValueError(_ui("该模型目录里没有 %s 变体（目录里实际有: %s）",
                             "this model directory has no %s variant (it actually has: %s)")
                         % (variant, have))
    quant = str(spec.get("quant") or "").strip().upper() or None
    if quant is None:
        rec = _vz.recommend(var["quants"], cuda_free_mib(), _has_nvidia())
        quant = rec["quant"]
        size = size or (str(rec.get("model_size") or "").lower() or None)
        print(f"[yache-voice] auto-quant: {quant}"
              f"{(' · ' + size) if size else ''} ({rec['reason']})",
              file=sys.stderr, flush=True)
    qf = next((q for q in var["quants"]
               if q["quant"] == quant
               and (size is None
                    or (q.get("model_size") or "1.7b") == size)), None)
    if qf is None:
        # name the sizes in the hint: with two builds sharing a tier label,
        # "it has: Q4_K_M" alone would still be a riddle
        have = ", ".join(sorted({
            q["quant"] + ((" · " + q["model_size"].upper())
                          if q.get("model_size") else "")
            for q in var["quants"]}))
        raise ValueError(_ui("该变体磁盘上没有 %s%s 量化文件（实际有: %s）",
                             "this variant has no %s%s quant file on disk (it has: %s)")
                         % (quant, (" · " + size.upper()) if size else "", have))
    device = spec.get("device")
    if device not in (None, "", "cpu", "cuda"):
        raise ValueError(_ui("device 只认 cpu / cuda / 自动，收到: %r", "device accepts only cpu / cuda / auto, got: %r") % device)
    base = str(scan["dir"])
    return (os.path.join(base, qf["file"]),
            os.path.join(base, scan["tokenizer"]["preferred"]), quant)


def _has_nvidia():
    try:
        import shutil
        return shutil.which("nvidia-smi") is not None
    except Exception:
        return False

# ---- Model cache (load per spec, release after each request) ----
_model = None
_model_key = None
_LAST_BACKEND = None      # backend actually loaded last ("cpu"/"cuda"/"auto")
_CPU_STICKY = False       # after a GPU failure stay on CPU for this process
_model_lock = threading.Lock()


def _get_model(spec=None):
    """Load (or swap for a different spec) the engine. Returns (model, quant)."""
    global _model, _model_key, _LAST_BACKEND
    if spec is None:
        spec = _load_spec()
    talker, tokenizer, quant = _resolve_files(spec)
    device = spec.get("device") or None
    if _CPU_STICKY or device == "cpu":
        backend = "cpu"
    elif device == "cuda":
        # Hard gate (2026-12-12, owner-approved; DSH parity): this
        # short-circuit skips resolve_backend() -- and with it the CUDA-DLL
        # guard -- so a pinned device without the accelerator pack used to
        # die with "no GGML backend available" (the 12-12 .venv incident).
        # Verify the runtime DLLs here too; degrade to CPU + log instead.
        backend = "cuda" if _cuda_runtime_present() else "cpu"
        if backend == "cpu":
            print("[yache-voice] hard gate: device=cuda pinned but CUDA"
                  " runtime DLLs missing -> CPU (install the GPU pack)",
                  file=sys.stderr, flush=True)
    else:
        backend = resolve_backend()
    key = (talker, tokenizer, backend)
    with _model_lock:
        if _model is not None and _model_key != key:
            _release_model_locked()
        if _model is None:
            t = time.time()
            # Add engine venv site-packages to sys.path for faster_qwen3_tts
            _venv_sp = str(_p.engine_site_packages())
            if _venv_sp not in sys.path:
                sys.path.insert(0, _venv_sp)
            _dll_dir = str(_p.dll_search_dir())
            if os.path.isdir(_dll_dir):
                os.add_dll_directory(_dll_dir)
            # Release-layout CUDA wiring (2026-12-12, owner-approved plan A):
            # the vendored qwentts_cpp ships the CPU build of qwen.dll (no
            # ggml-cuda in its lib/), while the accelerator pack carries the
            # -DGGML_CUDA=ON build. _binding.find_library() honours
            # QWENTTS_CPP_LIBRARY ahead of the package lib dir, so point it at
            # the pack's qwen.dll when the backend is CUDA. Without this the
            # venv-less path dies with GGML_BACKEND=CUDA0 -> "no GGML backend
            # available" (measured 2026-12-12: vendor dll fails, pack dll
            # synthesizes). An explicit QWENTTS_CPP_LIBRARY in the environment
            # always wins -- that stays the manual escape hatch.
            if backend == "cuda" and not os.environ.get("QWENTTS_CPP_LIBRARY", "").strip():
                try:
                    _pack_qwen = _p.dll_search_dir() / "qwen.dll"
                    if _pack_qwen.is_file():
                        os.environ["QWENTTS_CPP_LIBRARY"] = str(_pack_qwen)
                        print(f"[yache-voice] engine dll -> cuda pack: {_pack_qwen}",
                              file=sys.stderr, flush=True)
                except OSError:
                    pass
            # libsndfile setup-time fetch (catalog review 2026-12-23):
            # libsndfile is no longer a committed binary — make sure the
            # SHA-256-pinned official wheel's DLL is in place BEFORE
            # soundfile is imported (faster_qwen3_tts imports soundfile at
            # top level, which dlopens vendor/_soundfile_data/libsndfile).
            # Idempotent + fail-soft; if the fetch fails the import below
            # raises its own clear OSError and the panel shows the cause.
            try:
                import libsndfile_setup as _snd_setup        # direct-script
            except ImportError:
                from . import libsndfile_setup as _snd_setup  # package mode
            try:
                _snd_setup.ensure_libsndfile(log=lambda m: print(
                    f"[yache-voice] {m}", file=sys.stderr, flush=True))
            except Exception as _snd_exc:
                print(f"[yache-voice] libsndfile setup skipped: {_snd_exc}",
                      file=sys.stderr, flush=True)
            from faster_qwen3_tts import FasterQwen3TTS
            if backend == "cpu":
                os.environ["GGML_BACKEND"] = "CPU"
            elif backend == "cuda":
                os.environ["GGML_BACKEND"] = "CUDA0"
            else:
                os.environ.pop("GGML_BACKEND", None)
            _free = cuda_free_mib()
            print(f"[yache-voice] backend gate: {backend}"
                  + (f" (free VRAM {_free} MiB)" if _free is not None
                     else " (no nvidia-smi info)")
                  + f" quant={quant}", file=sys.stderr, flush=True)
            _model = FasterQwen3TTS.from_pretrained(
                os.path.dirname(talker) or ".",
                backend="ggml",
                gguf_talker_path=talker,
                gguf_codec_path=tokenizer,
                local_files_only=True,
            )
            _model_key = key
            _LAST_BACKEND = backend
            print(f"[yache-voice] model loaded in {time.time()-t:.1f}s",
                  file=sys.stderr, flush=True)
    return _model, quant


def _release_model():
    """Release TTS model + GPU memory back to the main LLM after playback.

    Closes the C-level runtime (qt_free) and drops our reference so gc can
    reclaim the Python objects. Next synthesize() re-loads (few seconds).
    """
    with _model_lock:
        _release_model_locked()


def _release_model_locked():
    global _model, _model_key
    if _model is None:
        return
    t = time.time()
    try:
        # GGMLQwen3TTS holds self.runtime (a QwenTTS). Close it -> qt_free.
        rt = getattr(_model, "runtime", None)
        if rt is not None and hasattr(rt, "close"):
            rt.close()
    except Exception as e:
        print(f"[yache-voice] close warn: {e}", file=sys.stderr)
    _model = None
    _model_key = None
    gc.collect()
    print(f"[yache-voice] model released in {time.time()-t:.1f}s", file=sys.stderr)


def _quality_ok(audio, sr):
    """Synthesis quality gate (audio is normalized float32 in -1.0..1.0).
    Returns False on a bad take -> the caller retries one more time."""
    import numpy as np
    if len(audio) == 0:
        return False
    if len(audio) < sr * 0.05:  # <50ms -> nothing was synthesized
        return False
    # over 85% of samples with abs value < 0.005 -> essentially all silence
    if float(np.mean(np.abs(audio) < 0.005)) > 0.85:
        return False
    # RMS sanity range
    rms = float(np.sqrt(np.mean(audio ** 2)))
    if rms < 0.003:   # near-silent
        return False
    if rms > 0.8:     # near clipping
        return False
    # clipping check: >30% of samples pinned to the ceiling
    if float(np.mean(np.abs(audio) > 0.95)) > 0.3:
        return False
    return True

# ---- Sentence splitting & silence trimming ----
# Sentence ends: CJK punctuation splits anywhere; Latin .!?; only splits when
# followed by whitespace/EOL (so the dots inside "a.m." / "e.g." are not cut
# mid-word — the old regex split "4:45 a.m." into "4:45 a" + "m", which made
# the model read the orphaned time fragment with Chinese habits), and even
# then a ".x." single-letter abbreviation tail (.m. of a.m.) suppresses it.
_SENT_RE = re.compile(r'(?<=[。！？；…])\s*|(?<=[.!?\;])(?<!\.[a-z]\.)(?=\s|$)')


_TIMEY_RE = re.compile(
    r"\d{1,2}[:：]\d{2}"                                  # 数字钟点 4:45
    r"|[〇零一二两三四五六七八九十百]{1,4}点"                # 汉字钟点 四点/十二点
    r"|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|"
    r"thirty|forty|fifty|o'clock|o)\b", re.I)             # 英文时间词 nine/o five(o=11-20 白名单写法)

def _split_sentences(text):
    """Sentence-level split; anything past MAX_LEN chars gets a second comma/pause split.
    Keeps one giant blob from blowing past max_new_tokens and being truncated mid-read.
    时间密集门(11-20 主人亲耳实锤)：1.7B talker 在一句里遇到两个及以上钟点会漂——
    英文时间词念成汉字("nine oh five"→九点零五)、汉字时间吞念("四点零分三十秒"→四点点半)，
    单独喂短句实测全对。故两个时间块绝不许合并进同一次生成，就地切开各自合成。"""
    MAX_LEN = 60
    parts = _SENT_RE.split(text)
    out = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if len(p) <= MAX_LEN and len(_TIMEY_RE.findall(p)) < 2:
            out.append(p)
            continue
        # oversized / time-dense: second-pass split on commas/pauses/colons/newlines
        sub = re.split(r"(?<=[，,、：:;\n])", p)
        buf = ""
        for s in sub:
            # flush before merge when: 会超长, 或 buf 与 s 各含时间块（两个钟点不进同一句）
            if buf and (len(buf) + len(s) > MAX_LEN or
                        (_TIMEY_RE.search(buf) and _TIMEY_RE.search(s))):
                out.append(buf)
                buf = ""
            buf += s
        if buf.strip():
            out.append(buf.strip())
    return [s for s in out if s.strip()]


def _trim_leading_silence(audio, sr):
    import numpy as np
    if len(audio) > sr * 0.5:
        rms_win = int(sr * 0.05)
        rms = np.array([np.abs(audio[i:i+rms_win]).mean() for i in range(0, len(audio)-rms_win, rms_win)])
        voiced = np.where(rms > 0.005)[0]
        if len(voiced) > 0:
            start = int(voiced[0] * rms_win)
            if start > 0:
                return audio[start:]
    return audio

# ---- VRAM pre-flight gate (health check before making any sound) ----


def cuda_free_mib():
    """Free VRAM (MiB) of the first NVIDIA GPU.

    Returns None when there is no NVIDIA GPU here, nvidia-smi is missing,
    or the driver is too busy to answer — fail-open: None means "cannot
    tell" and the engine's own best-device probe still runs. Never blocks
    the box: two queries max, each capped at 5 s, no polling loop (a
    VRAM-pressured driver blocks nvidia-smi, and hammering it is how
    probes strangle the whole machine).

    Windows landmine (measured 2026-11-11): this worker runs as a
    subprocess of a GUI process, so nvidia-smi.exe allocates its own
    console and its stdout vanishes into a hidden window — an empty
    capture, not an error. CREATE_NO_WINDOW keeps the pipe attached.
    """
    cmd, err = ["nvidia-smi", "--query-gpu=memory.free",
                "--format=csv,noheader,nounits"], None
    for _ in range(2):
        try:
            flags = 0x08000000 if os.name == "nt" else 0
            r = subprocess.run(cmd, capture_output=True, text=True,
                               timeout=5, creationflags=flags)
            if r.returncode == 0:
                line = r.stdout.strip().splitlines()[0] if r.stdout.strip() else ""
                if line:
                    return int(line)
            else:
                err = (r.stderr or "").strip()[:120] or f"exit {r.returncode}"
        except FileNotFoundError:
            return None            # no NVIDIA toolchain at all
        except Exception as exc:   # timeout etc: driver busy, don't insist
            err = str(exc)[:120]
    if err:
        print(f"[yache-voice] nvidia-smi unavailable: {err}", file=sys.stderr)
    return None


def _cuda_runtime_present() -> bool:
    """True when the CUDA runtime DLLs are physically present (the GPU
    accelerator pack is installed). Single source of truth for the hard
    gate -- called from BOTH resolve_backend()'s guard and _get_model()'s
    pinned-cuda branch (2026-12-12: that short-circuit used to skip the
    guard, so a pinned device without the pack died with "no GGML backend
    available" instead of degrading to CPU)."""
    try:
        dll_dir = _p.dll_search_dir()
        return ((dll_dir / "ggml-cuda.dll").is_file()
                and (dll_dir / "cublas64_12.dll").is_file())
    except OSError:
        return False


def resolve_backend():
    """Decide which ggml backend an auto-device load should use.

    Measured on a 24 GB box with the chat engine resident (free ≈ 1.9 G):
    the 1.7 B Q8 model still *loads* onto the GPU (WDDM page-faults it in,
    load 3.8 s -> 10.0 s, GPU 98 %) and synthesis then crawls so hard that
    one short sentence never finished in 150 s. A silent crawl is worse
    than an honest CPU run, so below the gate we pin the engine to its CPU
    backend through GGML_BACKEND — the native force-device switch in
    qwentts.cpp backend.h (works on the stock DLL, no code change).

    Called from _get_model(), i.e. once per load: the server releases the
    model after every request, so each reload re-checks current free VRAM
    and follows the chat engine coming and going.

    VA_TTS_BACKEND=cuda|cpu overrides the probe outright; the 3800 MiB
    gate (measured 1528 MiB model footprint + activations + headroom) is
    tunable via VA_TTS_MIN_FREE_MIB.
    """
    # Hard guard first: without the CUDA DLLs (GPU accelerator pack not
    # installed) every path, even an explicit VA_TTS_BACKEND=cuda, must pin
    # to the CPU backend — one safe path beats a crash or a silent crawl.
    if not _cuda_runtime_present():
        return "cpu"
    forced = os.environ.get("VA_TTS_BACKEND", "").strip().lower()
    if forced == "cpu":
        return "cpu"
    if forced == "cuda":
        return "cuda"
    free = cuda_free_mib()
    if free is None:
        return "auto"  # no NVIDIA / no nvidia-smi: let ggml pick its best
    gate = int(os.environ.get("VA_TTS_MIN_FREE_MIB", "3800"))
    return "cuda" if free >= gate else "cpu"

# ---- Voice resolution (ref triple for the tts.py inline path) ----


def _resolve_voice(spec=None):
    """Back-compat accessor used by tts.py inline mode: returns
    (ref_audio_or_speaker_or_instruct, ref_text, temperature). The hard gate
    stays: a clone voice needs an existing ref_audio, else fail fast."""
    if spec is None:
        spec = _load_spec()
    temp = _knob(spec, "temperature")
    kind = spec.get("kind")
    if kind == "speaker":
        speaker = (spec.get("speaker") or "").strip()
        if not speaker:
            raise RuntimeError(_ui("speaker 音色缺少 speaker 名字", "speaker-type voice is missing its speaker name"))
        return speaker, "", temp
    if kind == "design":
        instruct = (spec.get("instruct") or "").strip()
        if not instruct:
            raise RuntimeError(_ui("design 音色缺少声音描述 instruct", "design-type voice is missing its instruct description"))
        return instruct, "", temp
    ref_audio = spec.get("ref_audio")
    if not ref_audio or not os.path.isfile(ref_audio):
        raise RuntimeError(_ui(
            f"no usable clone voice: '{spec.get('name', '')}' 缺参考音频 （{ref_audio or '(未设置)'}）— 请先在音色克隆面板保存一个克隆音色",
            f"no usable clone voice: '{spec.get('name', '')}' has no reference audio ({ref_audio or '(unset)'}) — save a cloned voice in the voice-cloning panel first"))
    return ref_audio, (spec.get("ref_text") or "").strip() or None, temp

# ---- Generation dispatch (three kinds, shared sampling knobs) ----

# (11-20 摘除 _ref_spk_emb_cache：缓存路从未生效+已被耳朵判死，见 _gen_sentence 注释)


def _gen_sentence(M, spec, sent, quant=None):
    """Generate one sentence per spec kind; returns (audio_float32, sr)."""
    temp = _knob(spec, "temperature")
    # Language tag follows the sentence's script (2026-11-20 international
    # fix, owner: foreign users read aloud English). The old hardcoded
    # language="Chinese" pinned EVERY sentence — even pure-English ones —
    # to the Chinese language id, so the model read "4:45 a.m." as
    # 四点四十五. Probe on this machine (whisper-transcribed A/B/C, see
    # scratch/tts_probe_asr.py output): explicit English tag -> clean English
    # reading; "auto" -> first half English, second half degenerates into
    # gibberish on long sentences; Chinese tag -> full Chinese-isms. So:
    # CJK-bearing sentences keep the explicit Chinese tag (mixed prose reads
    # best in Chinese mode, owner-validated daily path); latin-only sentences
    # get the explicit English tag.
    lang = "Chinese" if _CJK_RE.search(sent) else "English"
    common = dict(language=lang, temperature=temp, do_sample=True,
                  top_p=_knob(spec, "top_p"), max_new_tokens=480,
                  repetition_penalty=_knob(spec, "repetition_penalty"))
    kind = spec.get("kind")
    if kind == "speaker":
        result = M.generate_custom_voice(
            text=sent, speaker=(spec.get("speaker") or "").strip(), **common)
        return result[0][0], result[1]
    if kind == "design":
        result = M.generate_voice_design(
            text=sent, instruct=(spec.get("instruct") or "").strip(), **common)
        return result[0][0], result[1]
    # clone: 每句 raw ICL = 11-20 主人亲耳全对定格形态(ab-icl-* 组)。原 spk-embedding
    # 缓存分支传的是引擎签名里不存在的 spk_emb/spk/spk_id(真名 ref_spk_emb 系)，缓存
    # 命中必 TypeError 被阶梯静默吞掉、从未真正生效；ref_spk_emb+xvec_only 官方缓存路
    # 同晚被主人耳朵判死(英文后半卡壳)。一并摘除，单路到底。
    ref_audio = spec.get("ref_audio")
    if not ref_audio or not os.path.isfile(ref_audio):
        raise ValueError(_ui("克隆音色需要参考音频文件，当前: %r（文件不存在？）",
                             "a clone voice needs a reference audio file, got: %r (file missing?)")
                         % (ref_audio or ""))
    ref_text = (spec.get("ref_text") or "").strip() or None
    result = M.generate_voice_clone(
        text=sent, ref_audio=ref_audio, ref_text=ref_text, **common)
    return result[0][0], result[1]


# 2026-12-12 (owner-approved fix 3): only GPU resource/availability errors
# earn the sticky-CPU flip. Markers cover engine OOM (ggml_cuda_alloc /
# cudaErrorMemoryAllocation / std::bad_alloc), CUDA driver errors, and
# backend-init failures ("no GGML backend available"). Anything else -- file
# locks, model bugs -- re-raises without downgrading the process backend for
# its whole lifetime (the old blanket catch flipped on every exception).
_GPU_FAIL_MARKERS = (
    "out of memory",
    "cuda",
    "alloc",
    "no ggml backend",
    "backend_init failed",
)


def _is_gpu_failure(exc):
    """True only for GPU resource/availability errors (see _GPU_FAIL_MARKERS)."""
    if isinstance(exc, MemoryError):
        return True
    msg = str(exc).lower()
    return any(m in msg for m in _GPU_FAIL_MARKERS)


def _gen_with_fallback(spec, sent):
    """One sentence with the design-doc §4 ladder: engine-side failures retry
    once on the CPU backend and stick there for this process (no flapping);
    CPU failure or data errors re-raise the original.

    2026-12-12 (owner-approved fixes 2+3, DSH parity):
    - model LOAD moved inside the try: a load-time failure (CUDA OOM in
      from_pretrained, WDDM page-in failure) used to escape the ladder
      entirely -- the call sat above the try -- killing the sentence with
      no CPU retry (DSH keeps get_model inside gen_sentence; Hermes was the
      asymmetric one).
    - the sticky flip is gated on _is_gpu_failure(exc): transient non-GPU
      errors (file locks, engine bugs) re-raise without poisoning the
      backend choice for the process lifetime.
    - ``_LAST_BACKEND or ""`` treats "never loaded" (None) as non-CPU, so
      a first-load GPU failure also earns the ladder.
    """
    global _CPU_STICKY
    for attempt in (1, 2):
        try:
            M, quant = _get_model(spec)
            return _gen_sentence(M, spec, sent, quant)
        except ValueError:
            raise                    # spec/data problems: retry changes nothing
        except Exception as exc:
            if (attempt == 1 and (_LAST_BACKEND or "") != "cpu"
                    and _is_gpu_failure(exc)):
                _CPU_STICKY = True
                with _model_lock:
                    _release_model_locked()
                print(f"[yache-voice] GPU generation failed ({exc}); this process fell back"
                      f"to the CPU backend and will retry", file=sys.stderr, flush=True)
                continue
            raise
    raise RuntimeError("unreachable")


def _est_speech_seconds(sent):
    """粗时长预算: 汉字 ~0.30s/字、拉丁 ~0.07s/字符，地板 1.5s。"""
    han = sum(1 for ch in sent if "\u4e00" <= ch <= "\u9fff")
    return max(1.5, han * 0.30 + (len(sent) - han) * 0.07)


def _gen_guarded(spec, sent):
    """时长守门(11-20 主人亲耳实锤 44s 复读案): penalty 归位 1.05 防崩后，时间句
    偶发复读循环把音频灌到 30-45s。超预算 2 倍+1.5s 判为循环，重抽一次取较短者——
    正常念读永远碰不到这条线，零误杀。"""
    audio, sr = _gen_with_fallback(spec, sent)
    import numpy as np
    dur = np.asarray(audio).size / max(sr, 1)
    cap = _est_speech_seconds(sent) * 2.0 + 1.5
    if dur > cap:
        print("[yache-voice] loop-guard: %.1fs 超预算 cap %.1fs，重抽一次: %r"
              % (dur, cap, sent[:50]), file=sys.stderr, flush=True)
        a2, sr2 = _gen_with_fallback(spec, sent)
        if np.asarray(a2).size / max(sr2, 1) < dur:
            audio, sr = a2, sr2
    return audio, sr

# ---- Main synthesize function (inline, zero disk I/O) ----


def synthesize(text: str) -> None:
    """Synthesize and play text. Zero disk, all in memory."""
    # Ensure engine venv deps (numpy/sounddevice/etc) are importable BEFORE
    # any of them — inline mode runs under the backend Python which lacks them.
    _venv_sp = str(_p.engine_site_packages())
    if _venv_sp not in sys.path:
        sys.path.insert(0, _venv_sp)
    import numpy as np
    import sounddevice as _sd

    t0 = time.time()

    text = normalize_symbols(text)
    text = normalize_times(text)
    text = normalize_units(text)
    text = normalize_numbers(text)

    if _p.skip_english_enabled():
        text = strip_english(text)
    text = normalize_polyphones(text)

    if not text:
        print(f"[yache-voice] empty text, skip")
        return

    spec = _load_spec()

    sentences = _split_sentences(text)
    _is_pipeline = len(sentences) > 1
    t_gen = time.time()

    if _is_pipeline:
        print(f"[yache-voice] PIPELINE: {len(sentences)} sentences")
        play_queue = _q.Queue(maxsize=4)
        sentinel = object()
        gen_errors = 0

        def _play_worker():
            while True:
                item = play_queue.get()
                if item is sentinel:
                    break
                audio, sr, idx = item
                try:
                    _sd.play(audio, sr)
                    _sd.wait()
                except Exception as e:
                    print(f"[yache-voice] play err sent{idx}: {e}", file=sys.stderr)
                    try:
                        _sd.stop()
                    except Exception:
                        pass
                finally:
                    del audio

        player = threading.Thread(target=_play_worker, daemon=True)
        player.start()

        for i, sent in enumerate(sentences):
            try:
                audio, sr = _gen_guarded(spec, sent)
                audio = _trim_leading_silence(audio, sr)
                play_queue.put((audio, sr, i))
                dur = len(audio) / sr
                print(f"[yache-voice] sent{i+1}/{len(sentences)}: {dur:.1f}s")
            except Exception as e:
                gen_errors += 1
                print(f"[yache-voice] sent{i+1} gen err: {e}", file=sys.stderr)

        play_queue.put(sentinel)
        player.join(timeout=300)
        if player.is_alive():
            print(f"[yache-voice] WARNING: player timeout, forcing stop", file=sys.stderr)
            try:
                _sd.stop()
            except Exception:
                pass

        gen_time = time.time() - t_gen
        print(f"[yache-voice] pipeline done: {len(sentences)} sents, {gen_errors} errs, {time.time()-t0:.1f}s")

    else:
        try:
            audio, sr = _gen_with_fallback(
                spec, sentences[0] if sentences else text)
            audio = _trim_leading_silence(audio, sr)
            _sd.play(audio, sr)
            _sd.wait()
            dur = len(audio) / sr
            gen_time = time.time() - t_gen
            rtf = gen_time / dur if dur > 0 else 0
            print(f"[yache-voice] done: {dur:.1f}s, RTF={rtf:.2f}, total={time.time()-t0:.1f}s")
        except Exception as e:
            print(f"[yache-voice] ERROR: {e}", file=sys.stderr)

    # Release TTS model + GPU memory back after playback is done
    _release_model()

# ---- Server mode (persistent, streaming PCM via stdout) ----
_TTS_IDLE_TIMEOUT = float(os.environ.get("QWEN3_TTS_IDLE_TIMEOUT", "300"))  # seconds


def _server_loop():
    """Persistent TTS server: reads JSON from stdin, writes PCM JSON to stdout.

    Protocol (newline-delimited JSON):
      stdin:  {"text": "...", "id": N}
      stdout: {"type": "pcm", "id": N, "sample_rate": 24000, "data": "<base64 int16>"}
              {"type": "done", "id": N}

    Exits automatically after _TTS_IDLE_TIMEOUT seconds of inactivity.
    """
    import numpy as np
    try:
        import librosa
    except ModuleNotFoundError:
        # librosa (and its scipy/numba tail) only exist to stretch the
        # stream 0.95x — a timbre nicety, never a reason to kill the whole
        # streaming read-aloud chain on a lean install (2026-11-19 fresh-
        # machine audit).
        librosa = None

    # Model load is lazy now (happens on the first request): READY comes
    # fast even when the spec is broken, and a bad spec yields a clean
    # error chunk instead of killing the worker at startup.
    print("READY", flush=True)

    # Idle watchdog: exit if no request for _TTS_IDLE_TIMEOUT seconds
    _last_activity = [time.time()]

    def _idle_watchdog():
        while True:
            time.sleep(10)
            if time.time() - _last_activity[0] > _TTS_IDLE_TIMEOUT:
                print("[yache-voice] idle timeout, exiting", file=sys.stderr)
                os._exit(0)
    threading.Thread(target=_idle_watchdog, daemon=True).start()

    for raw_line in sys.stdin.buffer:
        _last_activity[0] = time.time()
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            print(json.dumps({"type": "error", "msg": "bad json"}), flush=True)
            continue

        text = req.get("text", "")
        req_id = req.get("id", 0)
        text = normalize_symbols(text)
        text = normalize_times(text)
        text = normalize_units(text)
        text = normalize_numbers(text)
        if _p.skip_english_enabled():
            text = strip_english(text)
        text = normalize_polyphones(text)

        if not text:
            print(json.dumps({"type": "done", "id": req_id}), flush=True)
            continue

        # Re-read the spec every request: the model is released and
        # re-loaded per request anyway, so a voice or tier saved in the
        # panel takes effect on the very next reply — no restart, and no
        # stale-spec cache to explain away later.
        try:
            spec = _load_spec()
            print(f"[yache-voice] voice spec: kind={spec['kind']} "
                  f"variant={spec.get('variant')} name={spec.get('name', '')}",
                  file=sys.stderr, flush=True)
        except Exception as exc:
            print(json.dumps({"type": "error", "id": req_id,
                              "msg": str(exc)}), flush=True)
            continue

        req_spec = spec

        # ---- per-sentence streaming: print one PCM chunk (same req_id) the moment a sentence is ready ----
        # the renderer chains chunks by arrival order and the line reader happily takes many chunks per id,
        # so a long reply starts playing at its first sentence (the old build buffered all_audio to the end).
        sentences = _split_sentences(text) or [text]
        _gen_err = 0
        for _si, sent in enumerate(sentences):
            try:
                audio, sr = _gen_with_fallback(req_spec, sent)
                audio = _trim_leading_silence(audio, sr)
                # quality gate: retry once on a bad take (happens before print, so playback never doubles)
                if not _quality_ok(audio, sr):
                    print(f"[yache-voice] sent{_si+1} quality bad, retry", file=sys.stderr, flush=True)
                    audio, sr = _gen_with_fallback(req_spec, sent)
                    audio = _trim_leading_silence(audio, sr)
                # ease the pace ~5% (time-stretch, pitch preserved: keeps the soft feel without sounding hollow)
                if librosa is not None and len(audio) > sr * 0.1:  # >100ms only; and librosa is optional
                    audio = librosa.effects.time_stretch(audio, rate=0.95)
                pcm16 = np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)
                del audio
                _pcm_bytes = pcm16.tobytes()
                pcm_b64 = base64.b64encode(_pcm_bytes).decode("ascii")
                del pcm16, _pcm_bytes
                print(json.dumps({"type": "pcm", "id": req_id,
                                  "sample_rate": int(sr), "data": pcm_b64}), flush=True)
                del pcm_b64
                print(f"[yache-voice] A sent{_si+1}/{len(sentences)}", file=sys.stderr, flush=True)
            except Exception as e:
                _gen_err += 1
                print(json.dumps({"type": "error", "id": req_id, "msg": str(e)}), flush=True)

        print(json.dumps({"type": "done", "id": req_id}), flush=True)

        # Release TTS model + GPU memory back after each request. Prevents the
        # resident server from pinning VRAM while the user keeps chatting
        # (starving the main LLM). Next request re-loads via _get_model().
        _release_model()

# ---- Preview mode (dashboard draft: one text, wav in memory, nothing on disk) ----


def _preview_loop():
    """--preview with env VA_VOICE_JSON draft spec:
    stdin one {"text": ...} line -> stdout one result JSON line."""
    print("READY", flush=True)
    raw = sys.stdin.readline()
    try:
        text = (json.loads(raw or "{}").get("text") or "").strip()
        if not text:
            raise ValueError("empty text")
        spec = _load_spec()
        text = normalize_numbers(normalize_units(normalize_times(
            normalize_symbols(text))))
        if _p.skip_english_enabled():
            text = strip_english(text)
        text = normalize_polyphones(text)
        t0 = time.time()
        audio, sr = _gen_guarded(spec, text)
        audio = _trim_leading_silence(audio, sr)
        import numpy as np
        a = np.asarray(audio, dtype=np.float32)
        peak = float(np.max(np.abs(a))) if a.size else 0.0
        if peak > 0:
            a = a * (0.95 / peak)
        pcm16 = np.clip(a * 32767.0, -32768, 32767).astype(np.int16)
        import io as _io
        import wave as _wave
        buf = _io.BytesIO()
        with _wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(sr))
            wf.writeframes(pcm16.tobytes())
        print(json.dumps({"ok": True,
                          "wav_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
                          "sample_rate": int(sr),
                          "seconds": round(len(a) / float(sr), 2),
                          "elapsed": round(time.time() - t0, 1)},
                         ensure_ascii=False), flush=True)
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)},
                         ensure_ascii=False), flush=True)
    finally:
        _release_model()

# ---- Entry point ----
if __name__ == "__main__":
    if "--server" in sys.argv:
        _server_loop()
    elif "--preview" in sys.argv:
        _preview_loop()
    elif len(sys.argv) >= 2 and sys.argv[1] == "-":
        text = sys.stdin.read().strip()
        synthesize(text)
        print("[yache-voice] stdin mode done")
    else:
        print("Usage: worker.py [--server | --preview | - ]")
        sys.exit(1)

