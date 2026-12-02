from __future__ import annotations

import io
import json
import os
import tempfile
import textwrap
import unittest
import urllib.error
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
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


class ConfigTests(unittest.TestCase):
    def write_config(self, text: str) -> Path:
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        path = Path(tmpdir.name) / "config.toml"
        path.write_text(textwrap.dedent(text), encoding="utf-8")
        return path

    def test_repository_config_loads(self) -> None:
        config = ms.load_config()
        self.assertTrue(config.host)
        self.assertTrue(config.model)
        self.assertIn("{word}", config.prompts["ja"])
        self.assertIn("{word}", config.prompts["en"])

    def test_missing_explicit_config_raises(self) -> None:
        with self.assertRaises(ms.ConfigError):
            ms.load_config("no-such-config.toml")

    def test_llm_and_prompt_overrides(self) -> None:
        path = self.write_config(
            """
            [llm]
            host = "127.0.0.1:9999/"
            model = "my-model"
            temperature = 0.2
            timeout = 5

            [prompt]
            en = "Make {count} sentence(s) with {word}.{level}"
            """
        )
        config = ms.load_config(path)

        self.assertEqual(config.host, "http://127.0.0.1:9999")
        self.assertEqual(config.model, "my-model")
        self.assertEqual(config.temperature, 0.2)
        self.assertEqual(config.timeout, 5.0)
        self.assertEqual(config.prompts["en"], "Make {count} sentence(s) with {word}.{level}")
        # 未覆盖的语言继续使用内置模板。
        self.assertEqual(config.prompts["ja"], ms.DEFAULT_PROMPTS["ja"])

    def test_partial_config_keeps_defaults(self) -> None:
        path = self.write_config(
            """
            [llm]
            model = "tiny"
            """
        )
        config = ms.load_config(path)
        self.assertEqual(config.model, "tiny")
        self.assertEqual(config.host, ms.DEFAULT_HOST)
        self.assertEqual(config.temperature, ms.DEFAULT_TEMPERATURE)
        self.assertEqual(dict(config.prompts), ms.DEFAULT_PROMPTS)

    def test_unknown_key_is_reported(self) -> None:
        path = self.write_config(
            """
            [llm]
            modle = "typo"
            """
        )
        with self.assertRaises(ms.ConfigError) as ctx:
            ms.load_config(path)
        self.assertIn("modle", str(ctx.exception))

    def test_prompt_without_word_placeholder_is_rejected(self) -> None:
        path = self.write_config(
            """
            [prompt]
            en = "Write {count} sentences."
            """
        )
        with self.assertRaises(ms.ConfigError) as ctx:
            ms.load_config(path)
        self.assertIn("{word}", str(ctx.exception))

    def test_build_prompt_uses_config(self) -> None:
        config = ms.Config(
            prompts={"en": "SAY {word} x{count}{level}"},
            level_notes={"en": " [lvl={level}]"},
        )
        prompt = ms.build_prompt("cat", "en", 2, level="A1", config=config)
        self.assertEqual(prompt, "SAY cat x2 [lvl=A1]")
        self.assertEqual(ms.build_prompt("cat", "en", 2, config=config), "SAY cat x2")

    def test_config_drives_generation(self) -> None:
        config = ms.Config(model="from-config", host="example.test:1", temperature=0.1)
        calls: list[tuple[str, dict, float]] = []

        def fake_transport(url: str, payload: dict, timeout: float) -> dict:
            calls.append((url, payload, timeout))
            return {"response": "A cat sits.\n"}

        _lang, sentences = ms.generate_sentences(
            "cat", config=config, transport=fake_transport
        )
        self.assertEqual(sentences, ["A cat sits."])
        self.assertEqual(calls[0][0], "http://example.test:1/api/generate")
        self.assertEqual(calls[0][1]["model"], "from-config")
        self.assertEqual(calls[0][1]["options"]["temperature"], 0.1)

    def test_explicit_arguments_win_over_config(self) -> None:
        config = ms.Config(model="from-config", host="example.test:1")
        calls: list[tuple[str, dict, float]] = []

        def fake_transport(url: str, payload: dict, timeout: float) -> dict:
            calls.append((url, payload, timeout))
            return {"response": "A cat sits.\n"}

        ms.generate_sentences(
            "cat", model="cli-model", host="cli.test:2", config=config,
            transport=fake_transport,
        )
        self.assertEqual(calls[0][0], "http://cli.test:2/api/generate")
        self.assertEqual(calls[0][1]["model"], "cli-model")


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

    def test_main_uses_config_file(self) -> None:
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        path = Path(tmpdir.name) / "config.toml"
        path.write_text(
            textwrap.dedent(
                """
                [llm]
                model = "cfg-model"
                host = "cfg.test:3"
                temperature = 0.3
                timeout = 7
                """
            ),
            encoding="utf-8",
        )

        with mock.patch.object(
            ms, "generate_sentences", return_value=("en", ["A cat."])
        ) as generate:
            out = io.StringIO()
            with redirect_stdout(out):
                code = ms.main(["cat", "--config", str(path), "--json"])

        self.assertEqual(code, 0)
        kwargs = generate.call_args.kwargs
        self.assertEqual(kwargs["model"], "cfg-model")
        self.assertEqual(kwargs["host"], "http://cfg.test:3")
        self.assertEqual(kwargs["temperature"], 0.3)
        self.assertEqual(kwargs["timeout"], 7.0)
        self.assertEqual(json.loads(out.getvalue())["model"], "cfg-model")

    def test_main_reports_bad_config(self) -> None:
        err = io.StringIO()
        with redirect_stderr(err):
            code = ms.main(["cat", "--config", "no-such-config.toml"])
        self.assertEqual(code, 1)
        self.assertIn("找不到配置文件", err.getvalue())

    def test_cli_flags_win_over_config(self) -> None:
        config = ms.Config(model="cfg-model", host="cfg.test:3", temperature=0.3, timeout=7)
        args = ms.build_parser().parse_args(["cat", "-m", "cli-model", "--timeout", "9"])
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("OLLAMA_MODEL", None)
            os.environ.pop("OLLAMA_HOST", None)
            model, host, temperature, timeout = ms.resolve_settings(args, config)
        self.assertEqual(model, "cli-model")
        self.assertEqual(host, "cfg.test:3")
        self.assertEqual(temperature, 0.3)
        self.assertEqual(timeout, 9.0)

    def test_env_wins_over_config(self) -> None:
        config = ms.Config(model="cfg-model", host="cfg.test:3")
        args = ms.build_parser().parse_args(["cat"])
        with mock.patch.dict(
            os.environ, {"OLLAMA_MODEL": "env-model", "OLLAMA_HOST": "env.test:4"}
        ):
            model, host, _temperature, _timeout = ms.resolve_settings(args, config)
        self.assertEqual(model, "env-model")
        self.assertEqual(host, "env.test:4")


if __name__ == "__main__":
    unittest.main()
