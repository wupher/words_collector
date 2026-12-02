from __future__ import annotations

import io
import json
import unittest
import urllib.error
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

import make_sentences as ms


class ParseTests(unittest.TestCase):
    def test_numbered_lines(self) -> None:
        text = "1. The ending was a cliffhanger.\n2) She loves cliffhangers.\n"
        self.assertEqual(
            ms.parse_sentences(text),
            ["The ending was a cliffhanger.", "She loves cliffhangers."],
        )

    def test_bullets_labels_and_quotes(self) -> None:
        text = (
            "- Sentence 1: 「戻れ、私はもう大丈夫。」\n"
            "例文2：戻ってこないで。\n"
            "```\n"
            "3. 戻る前に、一度落ち着いて。\n"
            "```\n"
        )
        self.assertEqual(
            ms.parse_sentences(text),
            ["戻れ、私はもう大丈夫。", "戻ってこないで。", "戻る前に、一度落ち着いて。"],
        )

    def test_skips_preamble_and_splits_paragraph(self) -> None:
        text = "Here are three sentences: The cat sat down. It was tired! Was it?"
        self.assertEqual(
            ms.parse_sentences(text),
            ["The cat sat down.", "It was tired!", "Was it?"],
        )

    def test_deduplicates_and_limits(self) -> None:
        text = "同じ文です。\n同じ文です。\n別の文です。\n"
        self.assertEqual(ms.parse_sentences(text), ["同じ文です。", "別の文です。"])
        self.assertEqual(ms.parse_sentences(text, limit=1), ["同じ文です。"])


class PromptTests(unittest.TestCase):
    def test_japanese_prompt(self) -> None:
        prompt = ms.build_prompt("戻る", "ja", 3)
        self.assertIn("「戻る」", prompt)
        self.assertIn("3個", prompt)
        self.assertIn("日本語", prompt)

    def test_english_prompt(self) -> None:
        prompt = ms.build_prompt("stand out", "en", 2)
        self.assertIn('"stand out"', prompt)
        self.assertIn("2 short", prompt)
        self.assertIn("English", prompt)

    def test_resolve_lang(self) -> None:
        self.assertEqual(ms.resolve_lang("cliffhanger"), "en")
        self.assertEqual(ms.resolve_lang("戻る"), "ja")
        self.assertEqual(ms.resolve_lang("維持"), "ja")
        self.assertEqual(ms.resolve_lang("whatever", "ja"), "ja")
        with self.assertRaises(ms.GenerationError):
            ms.resolve_lang("點行")


class GenerateTests(unittest.TestCase):
    def test_generate_sentences_uses_ollama_api(self) -> None:
        calls: list[tuple[str, dict, float]] = []

        def fake_transport(url: str, payload: dict, timeout: float) -> dict:
            calls.append((url, payload, timeout))
            return {"response": "1. 明日は早く戻る。\n2. 家に戻って休む。\n"}

        lang, sentences = ms.generate_sentences(
            "戻る", count=2, model="translategemma", host="127.0.0.1:11434",
            transport=fake_transport,
        )

        self.assertEqual(lang, "ja")
        self.assertEqual(sentences, ["明日は早く戻る。", "家に戻って休む。"])
        url, payload, _timeout = calls[0]
        self.assertEqual(url, "http://127.0.0.1:11434/api/generate")
        self.assertEqual(payload["model"], "translategemma")
        self.assertFalse(payload["stream"])
        self.assertIn("戻る", payload["prompt"])

    def test_generate_sentences_unquotes_target_word(self) -> None:
        def fake_transport(url: str, payload: dict, timeout: float) -> dict:
            return {"response": "まず「戻る」ことを考えよう。\n"}

        _lang, sentences = ms.generate_sentences(
            "戻る", transport=fake_transport
        )
        self.assertEqual(sentences, ["まず戻ることを考えよう。"])

    def test_generate_sentences_reports_model_missing(self) -> None:
        def fake_transport(url: str, payload: dict, timeout: float) -> dict:
            raise urllib.error.HTTPError(
                url, 404, "Not Found", {}, io.BytesIO(b'{"error":"model not found"}')
            )

        with self.assertRaises(ms.GenerationError) as ctx:
            ms.generate_sentences("cliffhanger", transport=fake_transport)
        self.assertIn("ollama pull translategemma", str(ctx.exception))

    def test_generate_sentences_reports_connection_error(self) -> None:
        def fake_transport(url: str, payload: dict, timeout: float) -> dict:
            raise urllib.error.URLError("connection refused")

        with self.assertRaises(ms.GenerationError) as ctx:
            ms.generate_sentences("cliffhanger", transport=fake_transport)
        self.assertIn("ollama serve", str(ctx.exception))

    def test_generate_sentences_rejects_empty_output(self) -> None:
        with self.assertRaises(ms.GenerationError):
            ms.generate_sentences(
                "cliffhanger", transport=lambda url, payload, timeout: {"response": ""}
            )


class CliTests(unittest.TestCase):
    def test_main_prints_numbered_sentences(self) -> None:
        with mock.patch.object(
            ms,
            "generate_sentences",
            return_value=("en", ["A cliffhanger ending.", "What a cliffhanger!"]),
        ):
            out = io.StringIO()
            with redirect_stdout(out):
                code = ms.main(["cliffhanger", "-n", "2", "--number"])
        self.assertEqual(code, 0)
        self.assertEqual(
            out.getvalue(),
            "1. A cliffhanger ending.\n2. What a cliffhanger!\n",
        )

    def test_main_json_output(self) -> None:
        with mock.patch.object(
            ms, "generate_sentences", return_value=("ja", ["戻る。"]),
        ):
            out = io.StringIO()
            with redirect_stdout(out):
                code = ms.main(["戻る", "--json"])
        self.assertEqual(code, 0)
        data = json.loads(out.getvalue())
        self.assertEqual(data["word"], "戻る")
        self.assertEqual(data["lang"], "ja")
        self.assertEqual(data["sentences"], ["戻る。"])

    def test_main_reports_errors(self) -> None:
        with mock.patch.object(
            ms, "generate_sentences", side_effect=ms.GenerationError("boom")
        ):
            err = io.StringIO()
            with redirect_stderr(err):
                code = ms.main(["戻る"])
        self.assertEqual(code, 1)
        self.assertIn("boom", err.getvalue())


if __name__ == "__main__":
    unittest.main()
