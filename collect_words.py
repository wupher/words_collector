#!/usr/bin/env python3
"""从 Obsidian 日记的「単語」小节中收集日语 / 英语单词。

用法示例::

    # 默认读取 ~/Documents/minds/diary，输出 words.csv
    uv run words-collector

    # 指定日记目录和输出文件
    uv run words-collector ~/Documents/minds/diary -o words.csv

    # 同时生成 SQLite 数据库
    uv run words-collector --sqlite words.db

    # 额外按语言拆成 words_ja.csv / words_en.csv
    uv run words-collector --split-by-lang

只使用 Python 标准库，无需安装第三方依赖；工程由 uv 管理（见 pyproject.toml）。
"""

from __future__ import annotations

import argparse
import csv
import re
import sqlite3
import sys
import unicodedata
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

DEFAULT_DIARY = Path("~/Documents/minds/diary")

# 只匹配以「単語」作为全部标题文本的 Markdown 标题（允许前后空白）。
HEADING_RE = re.compile(r"^(#{1,6})\s*単語\s*$")
ANY_HEADING_RE = re.compile(r"^(#{1,6})\s+\S")

# 列表项：缩进 + 项目符号 + 正文。允许 "-　word" 这种全角空格。
BULLET_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?:[-*+]|\d+[.)])[ \t\u3000]+(?P<body>.*)$"
)

# 词条中用来分隔「单词」和「释义」的符号。
DELIMITER_RE = re.compile(r"[:：;；=\u3000\t]")

# 日语词条里常见的词性 / 语法标注，出现时只保留其前面的单词。
GRAMMAR_RE = re.compile(
    r"(?:自動詞|他動詞|五段|一段|サ変|カ変|形容動詞|形容詞|副詞|名詞|動詞|NSURU)",
    re.IGNORECASE,
)

# 日语注音：漢字「かな」。只把纯假名的「...」当作读音；
# 「易しい」这种汉字写法不算读音。
READING_RE = re.compile(r"「([^」]+)」")

# 仅用于把明显的粤语 / 繁体中文词条标成 zh，避免混进日语。
# 这些字符不是日文常用新字体，或为粤语专用字。
CANTONESE_MARKERS = set("啲冧唔咁嘅哋佢睇嚟喺呢嗰乜噉冇點學")

DATE_RE = re.compile(r"(\d{4}-\d{2}-\d{2})")

SENTENCE_PUNCT_RE = re.compile(r"[。．.!?！？]")
LATIN_RE = re.compile(r"[A-Za-z\u00C0-\u024F]")
KANA_RE = re.compile(r"[\u3040-\u30ff\u31f0-\u31ff]")
HAN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")


@dataclass
class WordStat:
    """一个去重后的单词及其出现统计。"""

    word: str
    lang: str
    num: int
    first_seen: str = ""
    last_seen: str = ""
    reading: str = ""


@dataclass
class _Acc:
    """内部累计结构。"""

    word: str
    lang: str
    num: int = 0
    first_seen: str = ""
    last_seen: str = ""
    reading: str = ""


def iter_sections(text: str) -> Iterator[list[str]]:
    """返回 Markdown 中每个「単語」标题下的正文行。

    小节在遇到同级或更高级标题时结束，因此 ``## 日本語`` 下的
    ``### 単語`` 不会把后面的 ``## ENGLISH`` 内容吃进来。
    """

    lines = text.splitlines()
    i = 0
    while i < len(lines):
        m = HEADING_RE.match(lines[i].strip())
        if not m:
            i += 1
            continue

        level = len(m.group(1))
        body: list[str] = []
        j = i + 1
        while j < len(lines):
            other = ANY_HEADING_RE.match(lines[j])
            if other and len(other.group(1)) <= level:
                break
            body.append(lines[j])
            j += 1

        yield body
        i = j


def detect_lang(text: str) -> str | None:
    """判断词条是日语、英语还是其它（zh）。"""

    if KANA_RE.search(text):
        return "ja"
    if HAN_RE.search(text):
        # 纯汉字词条大多是日语汉字词；只有明显的粤语/繁体字才归为 zh。
        if any(ch in CANTONESE_MARKERS for ch in text):
            return "zh"
        return "ja"
    if LATIN_RE.search(text):
        return "en"
    return None


def strip_markdown(text: str) -> str:
    """去掉词条中常见的 Markdown 标记。"""

    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)  # [text](url) -> text
    text = text.replace("**", "").replace("__", "").replace("`", "")
    text = re.sub(r"^\[[ xX]\]\s*", "", text)  # 任务列表复选框
    return text.strip()


def clean_head(raw: str) -> str:
    """从一行列表项里提取单词部分，并去除注音、词性等附注。"""

    # 拆掉 "word: 释义" / "word：释义" / "word　例句" 中的后半部分。
    head = DELIMITER_RE.split(raw, maxsplit=1)[0]
    head = strip_markdown(head)

    # 去掉注音「かな」、音标 (ipa)、方括号注音 [ipa]。
    head = re.sub(r"「[^」]*」", "", head)
    head = re.sub(r"（[^）]*）", "", head)
    head = re.sub(r"\([^)]*\)", "", head)
    head = re.sub(r"\[[^\]]*\]", "", head)

    # 统一全角/半角，便于去重。
    # 注意：这里保留 . ! ? 。！？，供后面判断是不是句子。
    head = unicodedata.normalize("NFKC", head)
    head = head.strip(" \t\u3000-—–:：;；,，\"'")
    return head


def split_variants(head: str) -> list[str]:
    """拆分 "screw / nail"、"答え・答える" 这种并列词条。"""

    return [p.strip() for p in re.split(r"\s*/\s*|・", head) if p.strip()]


def extract_reading(raw_head: str) -> str:
    """提取「かな」注音；汉字写法（如「易しい」）不算读音。"""

    for reading in READING_RE.findall(raw_head):
        reading = unicodedata.normalize("NFKC", reading).strip()
        if reading and KANA_RE.search(reading) and not HAN_RE.search(reading):
            return reading
    return ""


def normalize_word(word: str, lang: str) -> str:
    """生成用于去重的 key。"""

    word = unicodedata.normalize("NFKC", word)
    if lang == "ja":
        return re.sub(r"\s+", "", word)
    word = re.sub(r"\s+", " ", word).strip().lower()
    return word


def load_exclude_file(path: Path) -> set[str]:
    """读取排除列表：每行一个词，支持 # 注释。"""

    keys: set[str] = set()
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        normalized = unicodedata.normalize("NFKC", line)
        keys.add(re.sub(r"\s+", "", normalized))
        keys.add(re.sub(r"\s+", " ", normalized).strip().lower())
    return keys


def parse_entries(
    body: Iterable[str],
    *,
    include_nested: bool = False,
    do_split_variants: bool = True,
    keep_sentences: bool = False,
    max_en_words: int = 5,
    max_ja_chars: int = 12,
) -> list[tuple[str, str, str]]:
    """解析一个小节，返回 [(lang, word, reading), ...]。"""

    result: list[tuple[str, str, str]] = []

    for line in body:
        stripped = line.strip()
        if not stripped:
            continue
        # 跳过引用、表格、代码块、合并冲突标记等。
        if stripped.startswith((">", "|", "```", "<<<<<<<", "=======", ">>>>>>>")):
            continue
        if stripped.startswith("#"):
            continue

        m = BULLET_RE.match(line)
        if not m:
            continue

        indent = len(m.group("indent").expandtabs(4))
        if indent > 0 and not include_nested:
            continue

        content = m.group("body").strip()
        # 处理 "- - 両立する" 这种重复项目符号。
        while True:
            nested_bullet = BULLET_RE.match(content)
            if not nested_bullet:
                break
            content = nested_bullet.group("body").strip()

        # 反引号包起来的多半是例句，例如 `長い会議に付き合う`：...
        if content.startswith("`") and not keep_sentences:
            continue

        head = clean_head(content)
        if not head:
            continue

        lang = detect_lang(head)
        if lang not in ("ja", "en"):
            continue

        raw_head = strip_markdown(DELIMITER_RE.split(content, maxsplit=1)[0])
        reading = extract_reading(raw_head) if lang == "ja" else ""

        # 去掉日语词条里紧跟在单词后的说明。
        if lang == "ja":
            head = head.split()[0] if head.split() else ""
            head = GRAMMAR_RE.split(head, maxsplit=1)[0]
            head = re.split(r"[A-Za-z]", head, maxsplit=1)[0]
            head = head.strip(" \t-—–:：;；,，")
        else:
            head = re.sub(r"\s+", " ", head).strip()

        if not head:
            continue

        parts = split_variants(head) if do_split_variants else [head]

        for part in parts:
            part = part.strip(" \t-—–:：;；\"'")
            if not part:
                continue

            if not keep_sentences:
                if lang == "ja":
                    # 含句末标点、顿号或过长 => 视为句子/释义，而不是单词。
                    if (
                        SENTENCE_PUNCT_RE.search(part)
                        or "、" in part
                        or "，" in part
                        or len(part) > max_ja_chars
                    ):
                        continue
                else:
                    if SENTENCE_PUNCT_RE.search(part):
                        continue
                    if len(part.split()) > max_en_words:
                        continue

            # 通过句子判断后，再去掉首尾标点作为最终词形。
            # --keep-sentences 模式下保留句末标点，方便看出原句。
            if keep_sentences:
                part = part.strip(" \t-—–:：;；,，\"'")
            else:
                part = part.strip(" \t-—–:：;；,，.。、\"'")
            if not part:
                continue

            if lang == "en":
                if not LATIN_RE.search(part):
                    continue
                part = part.lower()

            result.append((lang, part, reading))

    return result


def collect(
    directory: Path,
    *,
    include_nested: bool = False,
    do_split_variants: bool = True,
    keep_sentences: bool = False,
    max_en_words: int = 5,
    max_ja_chars: int = 12,
    exclude: set[str] | None = None,
) -> list[WordStat]:
    """扫描目录下所有 .md 文件并汇总单词。"""

    acc: "OrderedDict[tuple[str, str, str], _Acc]" = OrderedDict()

    for path in sorted(directory.rglob("*.md")):
        try:
            text = path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            text = path.read_text(encoding="utf-8", errors="replace")

        date_match = DATE_RE.search(path.stem)
        day = date_match.group(1) if date_match else ""

        for body in iter_sections(text):
            for lang, word, reading in parse_entries(
                body,
                include_nested=include_nested,
                do_split_variants=do_split_variants,
                keep_sentences=keep_sentences,
                max_en_words=max_en_words,
                max_ja_chars=max_ja_chars,
            ):
                reading_key = re.sub(
                    r"\s+", "", unicodedata.normalize("NFKC", reading)
                )
                key = (lang, normalize_word(word, lang), reading_key)
                if not key[1]:
                    continue
                if exclude and (key[1] in exclude or word.lower() in exclude):
                    continue

                item = acc.get(key)
                if item is None:
                    item = _Acc(word=word, lang=lang, reading=reading)
                    acc[key] = item

                item.num += 1
                if day:
                    if not item.first_seen or day < item.first_seen:
                        item.first_seen = day
                    if not item.last_seen or day > item.last_seen:
                        item.last_seen = day

    stats: list[WordStat] = []

    # 同一个词形可能同时有「带读音」和「不带读音」的记录。
    # 如果只有一个读音，就把它们合并成一条；如果有多个读音（如 抱く「だく」/「いだく」），
    # 则按读音分开保留，避免把不同的词错误合并。
    grouped: "OrderedDict[tuple[str, str], list[_Acc]]" = OrderedDict()
    for (lang, surface_key, _reading_key), item in acc.items():
        grouped.setdefault((lang, surface_key), []).append(item)

    for (lang, _surface_key), items in grouped.items():
        readings = {item.reading for item in items if item.reading}
        if len(readings) <= 1:
            first = items[0]
            stats.append(
                WordStat(
                    word=first.word,
                    lang=lang,
                    num=sum(item.num for item in items),
                    first_seen=min(
                        (item.first_seen for item in items if item.first_seen),
                        default="",
                    ),
                    last_seen=max(
                        (item.last_seen for item in items if item.last_seen),
                        default="",
                    ),
                    reading=next(iter(readings), ""),
                )
            )
        else:
            for item in items:
                stats.append(
                    WordStat(
                        word=item.word,
                        lang=lang,
                        num=item.num,
                        first_seen=item.first_seen,
                        last_seen=item.last_seen,
                        reading=item.reading,
                    )
                )

    stats.sort(key=lambda s: (-s.num, s.lang, s.word))
    return stats


def write_csv(stats: Iterable[WordStat], path: Path) -> None:
    """写入 UTF-8-SIG 的 CSV，Excel 打开不会乱码。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["word", "lang", "reading", "num", "first_seen", "last_seen"])
        for s in stats:
            writer.writerow(
                [s.word, s.lang, s.reading, s.num, s.first_seen, s.last_seen]
            )


def write_sqlite(stats: Iterable[WordStat], path: Path) -> None:
    """写入 SQLite 数据库，表名为 words。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    try:
        with conn:
            conn.execute("DROP TABLE IF EXISTS words")
            conn.execute(
                """
                CREATE TABLE words (
                    word       TEXT NOT NULL,
                    lang       TEXT NOT NULL,
                    reading    TEXT NOT NULL DEFAULT '',
                    num        INTEGER NOT NULL,
                    first_seen TEXT,
                    last_seen  TEXT,
                    PRIMARY KEY (lang, word, reading)
                )
                """
            )
            conn.executemany(
                "INSERT INTO words (word, lang, reading, num, first_seen, last_seen) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (s.word, s.lang, s.reading, s.num, s.first_seen, s.last_seen)
                    for s in stats
                ],
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_words_num ON words(num DESC)")
    finally:
        conn.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="从 Obsidian 日记的「単語」小节收集日语/英语单词。"
    )
    parser.add_argument(
        "directory",
        nargs="?",
        type=Path,
        default=DEFAULT_DIARY,
        help=f"日记目录（默认: {DEFAULT_DIARY}）",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("words.csv"),
        help="CSV 输出路径（默认: words.csv）",
    )
    parser.add_argument(
        "--sqlite",
        type=Path,
        metavar="DB",
        help="额外写出 SQLite 数据库，例如 words.db",
    )
    parser.add_argument(
        "--split-by-lang",
        action="store_true",
        help="额外生成 words_ja.csv 和 words_en.csv",
    )
    parser.add_argument(
        "--include-nested",
        action="store_true",
        help="同时收录子列表里的相关词（默认只收顶层条目）",
    )
    parser.add_argument(
        "--keep-sentences",
        action="store_true",
        help="保留被判定为句子的条目（默认丢弃）",
    )
    parser.add_argument(
        "--no-split-variants",
        action="store_true",
        help='不拆分 "screw / nail"、"答え・答える" 这类并列词条',
    )
    parser.add_argument(
        "--max-en-words",
        type=int,
        default=5,
        help="英语词条最多词数，超过则视为句子丢弃（默认: 5）",
    )
    parser.add_argument(
        "--max-ja-chars",
        type=int,
        default=12,
        help="日语词条最大字符数，超过则视为句子丢弃（默认: 12）",
    )
    parser.add_argument(
        "--exclude-file",
        type=Path,
        metavar="FILE",
        help="排除列表文件：每行一个词，# 开头为注释",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    directory = args.directory.expanduser()
    # 允许直接传 vault 根目录（内含 diary/ 时自动进入 diary）。
    if (directory / "diary").is_dir():
        directory = directory / "diary"
    if not directory.is_dir():
        print(f"错误：目录不存在: {directory}", file=sys.stderr)
        return 1

    stats = collect(
        directory,
        include_nested=args.include_nested,
        do_split_variants=not args.no_split_variants,
        keep_sentences=args.keep_sentences,
        max_en_words=args.max_en_words,
        max_ja_chars=args.max_ja_chars,
        exclude=load_exclude_file(args.exclude_file) if args.exclude_file else None,
    )

    if not stats:
        print("没有找到任何单词，请检查目录和「単語」标题。", file=sys.stderr)
        return 1

    write_csv(stats, args.output.expanduser())

    if args.split_by_lang:
        for lang in ("ja", "en"):
            subset = [s for s in stats if s.lang == lang]
            out = args.output.with_name(f"{args.output.stem}_{lang}{args.output.suffix}")
            write_csv(subset, out.expanduser())

    if args.sqlite:
        write_sqlite(stats, args.sqlite.expanduser())

    ja = sum(1 for s in stats if s.lang == "ja")
    en = sum(1 for s in stats if s.lang == "en")
    total_occurrences = sum(s.num for s in stats)
    print(f"共 {len(stats)} 个去重词条（日语 {ja}，英语 {en}），累计出现 {total_occurrences} 次。")
    print(f"CSV 已写入: {args.output}")
    if args.split_by_lang:
        print(f"按语言拆分: {args.output.stem}_ja.csv / {args.output.stem}_en.csv")
    if args.sqlite:
        print(f"SQLite 已写入: {args.sqlite}")

    print("\n出现次数最多的 15 个词：")
    for s in stats[:15]:
        label = f"{s.word}（{s.reading}）" if s.reading else s.word
        print(f"  {label:<20} {s.lang}  x{s.num}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
