from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

import collect_words as cw


SAMPLE = """\
## 単語

- 返す「かえす」他動詞・五段
- 返す「かえす」
- stand out: 突出，显眼
- gonk:idiot
- 綺麗にしようと思っています。
- I'm fed up with it.
- 大胆「だいたん」；Na
- 答え・答える　しつもんに答えてください
- screw / nail
- 點行：怎麼走
\t- 二つ「ふたつ」
### 子标题

- 増える「ふえる」自動詞・一段

## 其它

- 外す「はずす」
"""


class ParseTests(unittest.TestCase):
    def collect_text(self, text: str, **kwargs) -> list[cw.WordStat]:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "2026-01-02.md").write_text(text, encoding="utf-8")
            return cw.collect(root, **kwargs)

    def as_pairs(self, stats: list[cw.WordStat]) -> list[tuple[str, str]]:
        return [(s.lang, s.word) for s in stats]

    def test_headwords_and_sentence_filtering(self) -> None:
        stats = self.collect_text(SAMPLE)
        pairs = set(self.as_pairs(stats))

        self.assertIn(("ja", "返す"), pairs)
        self.assertIn(("ja", "大胆"), pairs)
        self.assertIn(("ja", "答え"), pairs)
        self.assertIn(("ja", "答える"), pairs)
        self.assertIn(("ja", "増える"), pairs)
        self.assertIn(("en", "stand out"), pairs)
        self.assertIn(("en", "gonk"), pairs)
        self.assertIn(("en", "screw"), pairs)
        self.assertIn(("en", "nail"), pairs)

        # 句子、嵌套条目、下一个标题后的内容、中文词条都不收录。
        self.assertNotIn(("ja", "綺麗にしようと思っています"), pairs)
        self.assertNotIn(("en", "i'm fed up with it"), pairs)
        self.assertNotIn(("ja", "二つ"), pairs)
        self.assertNotIn(("ja", "外す"), pairs)
        self.assertNotIn(("ja", "點行"), pairs)

    def test_counts_and_dates(self) -> None:
        stats = self.collect_text(SAMPLE + "\n## 単語\n\n- 返す\n- stand out\n")
        by_word = {(s.lang, s.word): s for s in stats}

        self.assertEqual(by_word[("ja", "返す")].num, 3)
        self.assertEqual(by_word[("en", "stand out")].num, 2)
        self.assertEqual(by_word[("ja", "返す")].first_seen, "2026-01-02")
        self.assertEqual(by_word[("ja", "返す")].last_seen, "2026-01-02")

    def test_include_nested(self) -> None:
        stats = self.collect_text(SAMPLE, include_nested=True)
        self.assertIn(("ja", "二つ"), set(self.as_pairs(stats)))

    def test_keep_sentences(self) -> None:
        stats = self.collect_text(SAMPLE, keep_sentences=True)
        pairs = set(self.as_pairs(stats))
        self.assertIn(("ja", "綺麗にしようと思っています。"), pairs)

    def test_no_split_variants(self) -> None:
        stats = self.collect_text(SAMPLE, do_split_variants=False)
        pairs = set(self.as_pairs(stats))
        self.assertIn(("ja", "答え・答える"), pairs)
        self.assertIn(("en", "screw / nail"), pairs)

    def test_language_detection(self) -> None:
        self.assertEqual(cw.detect_lang("返す"), "ja")
        self.assertEqual(cw.detect_lang("バランス"), "ja")
        self.assertEqual(cw.detect_lang("維持"), "ja")
        self.assertEqual(cw.detect_lang("stand out"), "en")
        self.assertEqual(cw.detect_lang("點行"), "zh")

    def test_readings(self) -> None:
        text = """\
## 単語

- 抱く「だく」
- 抱く「いだく」
- やさしい「易しい」
- 手伝う「手伝う」
"""
        stats = self.collect_text(text)
        rows = {(s.word, s.reading): s for s in stats}
        self.assertIn(("抱く", "だく"), rows)
        self.assertIn(("抱く", "いだく"), rows)
        self.assertEqual(rows[("抱く", "だく")].num, 1)
        self.assertEqual(rows[("抱く", "いだく")].num, 1)
        # 汉字写法不算读音。
        self.assertIn(("やさしい", ""), rows)
        self.assertIn(("手伝う", ""), rows)

    def test_exclude_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "2026-01-02.md").write_text(SAMPLE, encoding="utf-8")
            exclude_file = root / "exclude.txt"
            exclude_file.write_text("# 示例\n返す\nStand Out\n", encoding="utf-8")
            stats = cw.collect(
                root, exclude=cw.load_exclude_file(exclude_file)
            )
        pairs = set((s.lang, s.word) for s in stats)
        self.assertNotIn(("ja", "返す"), pairs)
        self.assertNotIn(("en", "stand out"), pairs)
        self.assertIn(("en", "gonk"), pairs)


class OutputTests(unittest.TestCase):
    def test_csv_and_sqlite(self) -> None:
        stats = [
            cw.WordStat("返す", "ja", 2, "2026-01-01", "2026-01-02", "かえす"),
            cw.WordStat("stand out", "en", 1, "2026-01-02", "2026-01-02"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cw.write_csv(stats, root / "words.csv")
            csv_text = (root / "words.csv").read_text(encoding="utf-8-sig")
            self.assertIn("word,lang,reading,num,first_seen,last_seen", csv_text)
            self.assertIn("返す,ja,かえす,2,2026-01-01,2026-01-02", csv_text)

            cw.write_sqlite(stats, root / "words.db")
            with sqlite3.connect(root / "words.db") as conn:
                rows = conn.execute(
                    "SELECT word, lang, num FROM words ORDER BY num DESC"
                ).fetchall()
            self.assertEqual(rows, [("返す", "ja", 2), ("stand out", "en", 1)])


if __name__ == "__main__":
    unittest.main()
