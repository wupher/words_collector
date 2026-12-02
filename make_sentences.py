#!/usr/bin/env python3
"""用本地 Ollama 模型，为日语 / 英语单词生成例句。

用法示例::

    # 生成 1 个英语例句（默认模型 translategemma）
    uv run words-sentences cliffhanger

    # 生成 3 个日语例句
    uv run words-sentences 戻る -n 3

    # 换用别的本地模型
    uv run words-sentences 戻る -n 3 -m gemma4

    # 输出 JSON，方便其它脚本处理
    uv run words-sentences "stand out" --json

只使用 Python 标准库（urllib 调用 Ollama HTTP API），无需安装第三方依赖。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from typing import Callable

try:  # 作为包安装或被测试导入时
    from collect_words import detect_lang
except ImportError:  # 极端情况下作为独立脚本复制出去运行
    detect_lang = None  # type: ignore[assignment]

DEFAULT_MODEL = "translategemma"
DEFAULT_HOST = "http://127.0.0.1:11434"
DEFAULT_TIMEOUT = 120.0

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


def build_prompt(word: str, lang: str, count: int, *, level: str = "") -> str:
    """构造给 LLM 的提示词，并要求只输出例句本身。"""

    level_en = f" Use vocabulary and grammar suitable for {level} learners." if level else ""
    level_ja = f"（{level} 程度の学習者に分かる語彙と文法で）" if level else ""

    if lang == "ja":
        return (
            f"「{word}」という日本語の単語を使って、短く自然な日本語の例文を"
            f"{count}個作ってください。{level_ja}\n"
            "必要に応じて活用形に変えてかまいませんが、別の単語には置き換えないでください。\n"
            "単語を引用符や括弧で囲まないでください。説明や翻訳は書かないでください。\n"
            "例文だけを1行に1つ、番号を付けずに出力してください。"
        )

    return (
        f'Write {count} short, natural English sentence(s), each using the word "{word}".'
        f"{level_en}\n"
        "You may change the word's form (plural, tense, etc.) if needed, but do not "
        "replace it with a different word.\n"
        "Do not put the word in quotes, do not explain it, and do not add translations.\n"
        "Output only the sentences, one per line, without numbering."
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
    model: str = DEFAULT_MODEL,
    host: str = DEFAULT_HOST,
    temperature: float = 0.7,
    seed: int | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    level: str = "",
    transport: Transport | None = None,
) -> tuple[str, list[str]]:
    """调用 Ollama 生成例句，返回 (语言, 例句列表)。"""

    word = word.strip()
    if not word:
        raise GenerationError("单词不能为空。")
    if count < 1:
        raise GenerationError("例句数量必须大于 0。")

    resolved_lang = resolve_lang(word, lang)
    prompt = build_prompt(word, resolved_lang, count, level=level)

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
            "请确认 `ollama serve` 正在运行，或用 --host 指定地址。"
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
        description="用本地 Ollama 模型为日语/英语单词生成例句。",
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
        "-m",
        "--model",
        default=os.environ.get("OLLAMA_MODEL", DEFAULT_MODEL),
        help=f"Ollama 模型名（默认: {DEFAULT_MODEL}，可用环境变量 OLLAMA_MODEL）",
    )
    parser.add_argument(
        "--lang",
        choices=("auto", "en", "ja"),
        default="auto",
        help="例句语言（默认 auto，根据单词自动判断）",
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("OLLAMA_HOST", DEFAULT_HOST),
        help=f"Ollama 地址（默认: {DEFAULT_HOST}，可用环境变量 OLLAMA_HOST）",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="采样温度，越高越发散（默认: 0.7）",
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
        default=DEFAULT_TIMEOUT,
        metavar="SEC",
        help=f"请求超时秒数（默认: {DEFAULT_TIMEOUT:g}）",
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


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        lang, sentences = generate_sentences(
            args.word,
            count=args.count,
            lang=args.lang,
            model=args.model,
            host=args.host,
            temperature=args.temperature,
            seed=args.seed,
            timeout=args.timeout,
            level=args.level,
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
                    "model": args.model,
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
