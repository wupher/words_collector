#!/usr/bin/env python3
"""用本地 Ollama 模型，为日语 / 英语单词生成例句。

用法示例::

    # 生成 1 个英语例句（模型、地址、提示词来自 config.toml）
    uv run words-sentences cliffhanger

    # 生成 3 个日语例句
    uv run words-sentences 戻る -n 3

    # 临时换用别的本地模型
    uv run words-sentences 戻る -n 3 -m gemma4

    # 使用指定的配置文件
    uv run words-sentences 戻る --config ~/my-config.toml

    # 输出 JSON，方便其它脚本处理
    uv run words-sentences "stand out" --json

模型地址、模型名、采样参数和提示词都在 config.toml 里，可直接修改；
找不到配置文件时使用本模块内置的默认值。
只使用 Python 标准库（tomllib + urllib 调用 Ollama HTTP API），无需第三方依赖。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tomllib
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping

try:  # 作为包安装或被测试导入时
    from collect_words import detect_lang
except ImportError:  # 极端情况下作为独立脚本复制出去运行
    detect_lang = None  # type: ignore[assignment]

CONFIG_FILE_NAME = "config.toml"
CONFIG_ENV_VAR = "WORDS_SENTENCES_CONFIG"

DEFAULT_MODEL = "translategemma"
DEFAULT_HOST = "http://127.0.0.1:11434"
DEFAULT_TEMPERATURE = 0.7
DEFAULT_TIMEOUT = 120.0

# 提示词模板里的占位符：{word} / {count} / {level}
DEFAULT_PROMPTS: dict[str, str] = {
    "ja": (
        "「{word}」という日本語の単語を使って、短く自然な日本語の例文を"
        "{count}個作ってください。{level}\n"
        "必要に応じて活用形に変えてかまいませんが、別の単語には置き換えないでください。\n"
        "単語を引用符や括弧で囲まないでください。説明や翻訳は書かないでください。\n"
        "例文だけを1行に1つ、番号を付けずに出力してください。"
    ),
    "en": (
        'Write {count} short, natural English sentence(s), each using the word "{word}".'
        "{level}\n"
        "You may change the word's form (plural, tense, etc.) if needed, but do not "
        "replace it with a different word.\n"
        "Do not put the word in quotes, do not explain it, and do not add translations.\n"
        "Output only the sentences, one per line, without numbering."
    ),
}

# --level 不为空时填进模板的 {level} 位置。
DEFAULT_LEVEL_NOTES: dict[str, str] = {
    "ja": "（{level} 程度の学習者に分かる語彙と文法で）",
    "en": " Use vocabulary and grammar suitable for {level} learners.",
}

# transport(url, payload, timeout) -> 解析后的 JSON dict
Transport = Callable[[str, dict, float], dict]

QUOTE_PAIRS = {
    '"': '"',
    "'": "'",
    "“": "”",
    "‘": "’",
    "「": "」",
    "『": "』",
}

# "1. " / "1) " / "1、" / "- " / "• " / "（1）" 等前缀。
LIST_PREFIX_RE = re.compile(
    r"^\s*(?:[-*•・]|\(?\d+[.)、:：]|[（(]\d+[)）])\s*"
)
LABEL_PREFIX_RE = re.compile(
    r"^\s*(?:例文|例句|sentence|example)\s*\d*\s*[:：.)、-]\s*", re.IGNORECASE
)
# "Here are three sentences:" 这类引导语，避免被当成第一句。
INTRO_PREFIX_RE = re.compile(
    r"^\s*(?:here (?:are|is)|below are|the following|these are|"
    r"以下|では|例文|日本語の例文|英文).*?[:：]\s*",
    re.IGNORECASE,
)

# 一行里挤了多句时，按句末标点拆开。
SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?])\s*|(?<=[.!?])\s+")
SENTENCE_END_RE = re.compile(r"[。！？!?]$")


class GenerationError(RuntimeError):
    """调用 Ollama 或解析结果失败。"""


class ConfigError(GenerationError):
    """配置文件缺失、无法解析或内容不合法。"""


@dataclass(frozen=True)
class Config:
    """LLM 连接参数与提示词配置，默认值等同于内置行为。"""

    host: str = DEFAULT_HOST
    model: str = DEFAULT_MODEL
    temperature: float = DEFAULT_TEMPERATURE
    timeout: float = DEFAULT_TIMEOUT
    prompts: Mapping[str, str] = field(
        default_factory=lambda: dict(DEFAULT_PROMPTS)
    )
    level_notes: Mapping[str, str] = field(
        default_factory=lambda: dict(DEFAULT_LEVEL_NOTES)
    )


DEFAULT_CONFIG = Config()

_TOP_LEVEL_KEYS = ("llm", "prompt")
_LLM_KEYS = ("host", "model", "temperature", "timeout")
_LEVEL_SECTION = "level"


def config_candidates() -> list[Path]:
    """按优先级列出会自动查找的配置文件路径。"""

    candidates: list[Path] = []

    env_path = os.environ.get(CONFIG_ENV_VAR)
    if env_path:
        candidates.append(Path(env_path).expanduser())

    candidates.append(Path.cwd() / CONFIG_FILE_NAME)
    candidates.append(Path(__file__).resolve().with_name(CONFIG_FILE_NAME))

    xdg_home = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg_home).expanduser() if xdg_home else Path.home() / ".config"
    candidates.append(base / "words_collector" / CONFIG_FILE_NAME)

    # 去重，但保持顺序。
    unique: list[Path] = []
    seen: set[Path] = set()
    for path in candidates:
        if path in seen:
            continue
        seen.add(path)
        unique.append(path)
    return unique


def find_config_file(path: str | os.PathLike[str] | None = None) -> Path | None:
    """定位配置文件；显式指定时必须存在，否则在默认位置里找。"""

    if path is not None:
        explicit = Path(path).expanduser()
        if not explicit.is_file():
            raise ConfigError(f"找不到配置文件：{explicit}")
        return explicit

    for candidate in config_candidates():
        if candidate.is_file():
            return candidate
    return None


def _table(data: Mapping[str, object], key: str, source: str) -> dict:
    value = data.get(key, {})
    if not isinstance(value, dict):
        raise ConfigError(f"{source}: [{key}] 必须是一个 TOML 表。")
    return value


def _reject_unknown(
    table: Mapping[str, object], allowed: tuple[str, ...], section: str, source: str
) -> None:
    unknown = [key for key in table if key not in allowed]
    if unknown:
        where = f"[{section}]" if section else "顶层"
        raise ConfigError(
            f"{source}: {where} 里有不认识的配置项：{', '.join(map(str, unknown))}。"
            f"可用项：{', '.join(allowed)}。"
        )


def _str_option(
    table: Mapping[str, object], key: str, default: str, source: str
) -> str:
    value = table.get(key, default)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{source}: [llm].{key} 必须是非空字符串。")
    return value.strip()


def _float_option(
    table: Mapping[str, object], key: str, default: float, source: str
) -> float:
    value = table.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{source}: [llm].{key} 必须是数字。")
    if value <= 0:
        raise ConfigError(f"{source}: [llm].{key} 必须大于 0。")
    return float(value)


def _prompt_table(
    prompt: Mapping[str, object], source: str
) -> tuple[dict[str, str], dict[str, str]]:
    """拆分 [prompt] 里的语言模板和 [prompt.level] 难度提示。"""

    level_table = _table(prompt, _LEVEL_SECTION, f"{source} 的 [prompt]")
    _reject_unknown(level_table, tuple(DEFAULT_LEVEL_NOTES), "prompt.level", source)

    prompts = dict(DEFAULT_PROMPTS)
    for key, value in prompt.items():
        if key == _LEVEL_SECTION:
            continue
        if not isinstance(value, str):
            raise ConfigError(f"{source}: [prompt].{key} 必须是字符串。")
        prompts[str(key)] = value

    level_notes = dict(DEFAULT_LEVEL_NOTES)
    for key, value in level_table.items():
        if not isinstance(value, str):
            raise ConfigError(f"{source}: [prompt.level].{key} 必须是字符串。")
        level_notes[str(key)] = value

    for lang, template in prompts.items():
        for placeholder in ("{word}", "{count}"):
            if placeholder not in template:
                raise ConfigError(
                    f"{source}: [prompt].{lang} 缺少占位符 {placeholder}。"
                    "可用占位符：{word}、{count}、{level}。"
                )
    for lang, note in level_notes.items():
        if "{level}" not in note:
            raise ConfigError(
                f"{source}: [prompt.level].{lang} 缺少占位符 {{level}}。"
            )

    return prompts, level_notes


def config_from_data(data: Mapping[str, object], source: str = CONFIG_FILE_NAME) -> Config:
    """把解析后的 TOML 数据转换成 Config（未写的项沿用默认值）。"""

    _reject_unknown(data, _TOP_LEVEL_KEYS, "", source)

    llm = _table(data, "llm", source)
    _reject_unknown(llm, _LLM_KEYS, "llm", source)

    prompts, level_notes = _prompt_table(_table(data, "prompt", source), source)

    return Config(
        host=normalize_host(_str_option(llm, "host", DEFAULT_HOST, source)),
        model=_str_option(llm, "model", DEFAULT_MODEL, source),
        temperature=_float_option(llm, "temperature", DEFAULT_TEMPERATURE, source),
        timeout=_float_option(llm, "timeout", DEFAULT_TIMEOUT, source),
        prompts=prompts,
        level_notes=level_notes,
    )


def load_config(path: str | os.PathLike[str] | None = None) -> Config:
    """读取配置文件；没有配置文件时返回内置默认配置。"""

    config_file = find_config_file(path)
    if config_file is None:
        return DEFAULT_CONFIG

    try:
        with config_file.open("rb") as handle:
            data = tomllib.load(handle)
    except OSError as exc:
        raise ConfigError(f"无法读取配置文件 {config_file}：{exc}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"配置文件 {config_file} 格式错误：{exc}") from exc

    return config_from_data(data, str(config_file))


def _http_transport(url: str, payload: dict, timeout: float) -> dict:
    """向 Ollama 发一个非流式 JSON 请求。"""

    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = response.read().decode("utf-8")
    try:
        return json.loads(body)
    except json.JSONDecodeError as exc:  # pragma: no cover - 正常服务不会发生
        raise GenerationError(f"Ollama 返回了无法解析的响应: {exc}") from exc


def normalize_host(host: str) -> str:
    """允许 OLLAMA_HOST 写成 127.0.0.1:11434 这种形式。"""

    host = host.strip().rstrip("/")
    if not host:
        return DEFAULT_HOST
    if "://" not in host:
        host = "http://" + host
    return host


def resolve_lang(word: str, lang: str = "auto") -> str:
    """确定例句语言；auto 根据单词本身判断。"""

    if lang not in ("auto", "en", "ja"):
        raise GenerationError(f"不支持的语言: {lang}（可选 auto / en / ja）")
    if lang != "auto":
        return lang

    if detect_lang is None:
        raise GenerationError("无法自动判断语言，请用 --lang en/ja 指定。")

    detected = detect_lang(word)
    if detected not in ("en", "ja"):
        raise GenerationError(
            f"无法判断「{word}」是英语还是日语，请用 --lang en/ja 指定。"
        )
    return detected


def build_prompt(
    word: str,
    lang: str,
    count: int,
    *,
    level: str = "",
    config: Config | None = None,
) -> str:
    """用配置里的模板构造提示词，并要求只输出例句本身。"""

    config = config or DEFAULT_CONFIG
    template = config.prompts.get(lang)
    if template is None:
        raise ConfigError(
            f"config.toml 的 [prompt] 里没有语言「{lang}」的模板。"
            f"可用语言：{', '.join(sorted(config.prompts))}。"
        )

    level_note = ""
    if level:
        note = config.level_notes.get(lang, "{level}")
        level_note = note.replace("{level}", level)

    # 用 replace 而不是 format，模板里有其它花括号也不会报错。
    return (
        template.replace("{word}", word)
        .replace("{count}", str(count))
        .replace("{level}", level_note)
    )


def _clean_line(line: str) -> str:
    """去掉编号、项目符号、标签和整体包裹的引号。"""

    line = line.strip()
    if line.startswith(("```", "~~~")):
        return ""

    line = LIST_PREFIX_RE.sub("", line)
    line = LABEL_PREFIX_RE.sub("", line)
    line = INTRO_PREFIX_RE.sub("", line)
    line = line.strip()

    # 只去掉成对包裹整句的引号，保留句中引号。
    changed = True
    while changed and len(line) >= 2:
        changed = False
        closing = QUOTE_PAIRS.get(line[0])
        if closing and line.endswith(closing):
            line = line[1:-1].strip()
            changed = True

    return line


def _unquote_target(sentence: str, word: str) -> str:
    """去掉模型给目标词加的引号，例如「戻る」-> 戻る。"""

    for left, right in (
        ("「", "」"),
        ("『", "』"),
        ('"', '"'),
        ("“", "”"),
        ("'", "'"),
    ):
        sentence = sentence.replace(f"{left}{word}{right}", word)
    return sentence


def parse_sentences(text: str, *, limit: int | None = None) -> list[str]:
    """把模型输出整理成例句列表。"""

    sentences: list[str] = []

    for raw_line in text.splitlines():
        cleaned = _clean_line(raw_line)
        if not cleaned:
            continue
        # 跳过 "Here are three sentences:" 这种引导语。
        if cleaned.endswith((":", "：")) and not SENTENCE_END_RE.search(cleaned):
            continue

        # 一行里有多句时拆开；单行只有一句时保持原样。
        parts = [p.strip() for p in SENTENCE_SPLIT_RE.split(cleaned) if p.strip()]
        for part in parts:
            part = _clean_line(part)
            if part:
                sentences.append(part)

    # 去重但保持顺序。
    seen: set[str] = set()
    unique: list[str] = []
    for sentence in sentences:
        key = sentence.casefold()
        if key in seen:
            continue
        seen.add(key)
        unique.append(sentence)

    if limit is not None:
        unique = unique[:limit]
    return unique


def generate_sentences(
    word: str,
    *,
    count: int = 1,
    lang: str = "auto",
    model: str | None = None,
    host: str | None = None,
    temperature: float | None = None,
    seed: int | None = None,
    timeout: float | None = None,
    level: str = "",
    config: Config | None = None,
    transport: Transport | None = None,
) -> tuple[str, list[str]]:
    """调用 Ollama 生成例句，返回 (语言, 例句列表)。

    未显式传入的 model / host / temperature / timeout 取自 config。
    """

    config = config or DEFAULT_CONFIG
    model = model or config.model
    host = host or config.host
    temperature = config.temperature if temperature is None else temperature
    timeout = config.timeout if timeout is None else timeout

    word = word.strip()
    if not word:
        raise GenerationError("单词不能为空。")
    if count < 1:
        raise GenerationError("例句数量必须大于 0。")

    resolved_lang = resolve_lang(word, lang)
    prompt = build_prompt(word, resolved_lang, count, level=level, config=config)

    options: dict[str, object] = {"temperature": temperature}
    if seed is not None:
        options["seed"] = seed

    payload: dict[str, object] = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": options,
    }

    url = normalize_host(host) + "/api/generate"
    transport = transport or _http_transport

    try:
        data = transport(url, payload, timeout)
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace").strip()
        except Exception:  # pragma: no cover - 仅用于错误提示
            pass
        finally:
            exc.close()
        if exc.code == 404:
            hint = f"模型「{model}」可能还没下载，先运行: ollama pull {model}"
            raise GenerationError(hint + (f"\n{detail}" if detail else "")) from exc
        message = f"Ollama 返回 HTTP {exc.code}"
        raise GenerationError(message + (f": {detail}" if detail else "")) from exc
    except urllib.error.URLError as exc:
        host_url = normalize_host(host)
        raise GenerationError(
            f"无法连接 Ollama（{host_url}）：{exc.reason}\n"
            "请确认 `ollama serve` 正在运行，"
            "并检查 config.toml 里的 [llm].host 或 --host 参数。"
        ) from exc
    except TimeoutError as exc:
        raise GenerationError(
            f"等待 Ollama 响应超时（{timeout:g} 秒），可增大 --timeout。"
        ) from exc

    if not isinstance(data, dict):
        raise GenerationError("Ollama 返回的响应格式不正确。")

    if data.get("error"):
        raise GenerationError(f"Ollama 出错: {data['error']}")

    response_text = data.get("response")
    if not isinstance(response_text, str) or not response_text.strip():
        raise GenerationError("Ollama 没有返回任何例句。")

    sentences = parse_sentences(response_text, limit=count)
    if not sentences:
        raise GenerationError("没能从模型输出中解析出例句。")

    sentences = [_unquote_target(sentence, word) for sentence in sentences]
    return resolved_lang, sentences


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="words-sentences",
        description="用本地 Ollama 模型为日语/英语单词生成例句（模型与提示词见 config.toml）。",
    )
    parser.add_argument("word", help="要造句的英语或日语单词/短语")
    parser.add_argument(
        "-n",
        "--count",
        type=int,
        default=1,
        metavar="N",
        help="生成几个例句（默认: 1）",
    )
    parser.add_argument(
        "--config",
        default=None,
        metavar="FILE",
        help=(
            "配置文件路径（默认依次查找 "
            f"${CONFIG_ENV_VAR}、./{CONFIG_FILE_NAME}、脚本同目录、"
            f"~/.config/words_collector/{CONFIG_FILE_NAME}）"
        ),
    )
    parser.add_argument(
        "-m",
        "--model",
        default=None,
        help=f"Ollama 模型名（默认取 config.toml，内置默认: {DEFAULT_MODEL}）",
    )
    parser.add_argument(
        "--lang",
        choices=("auto", "en", "ja"),
        default="auto",
        help="例句语言（默认 auto，根据单词自动判断）",
    )
    parser.add_argument(
        "--host",
        default=None,
        help=f"Ollama 地址（默认取 config.toml，内置默认: {DEFAULT_HOST}）",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help=f"采样温度，越高越发散（默认取 config.toml，内置默认: {DEFAULT_TEMPERATURE:g}）",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="随机种子，指定后可复现结果",
    )
    parser.add_argument(
        "--level",
        default="",
        metavar="LEVEL",
        help="难度提示，例如 beginner / JLPT N3 / CEFR B1（默认不限制）",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        metavar="SEC",
        help=f"请求超时秒数（默认取 config.toml，内置默认: {DEFAULT_TIMEOUT:g}）",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="以 JSON 输出（包含 word / lang / model / sentences）",
    )
    parser.add_argument(
        "--number",
        action="store_true",
        help="输出时给例句加编号",
    )
    return parser


def resolve_settings(
    args: argparse.Namespace, config: Config
) -> tuple[str, str, float, float]:
    """命令行 > 环境变量 > 配置文件 > 内置默认值。"""

    model = args.model or os.environ.get("OLLAMA_MODEL") or config.model
    host = args.host or os.environ.get("OLLAMA_HOST") or config.host
    temperature = config.temperature if args.temperature is None else args.temperature
    timeout = config.timeout if args.timeout is None else args.timeout
    return model, host, temperature, timeout


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1

    model, host, temperature, timeout = resolve_settings(args, config)

    try:
        lang, sentences = generate_sentences(
            args.word,
            count=args.count,
            lang=args.lang,
            model=model,
            host=host,
            temperature=temperature,
            seed=args.seed,
            timeout=timeout,
            level=args.level,
            config=config,
        )
    except GenerationError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1

    if args.json:
        print(
            json.dumps(
                {
                    "word": args.word,
                    "lang": lang,
                    "model": model,
                    "sentences": sentences,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        for index, sentence in enumerate(sentences, start=1):
            if args.number:
                print(f"{index}. {sentence}")
            else:
                print(sentence)

    if len(sentences) < args.count:
        print(
            f"提示：只解析出 {len(sentences)} 个例句（请求 {args.count} 个），"
            "可以重试或调高 --temperature。",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
