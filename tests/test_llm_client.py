import os
import unittest
from unittest.mock import MagicMock, patch

from meterwatch import llm


def _response(status=200, payload=None, text="", headers=None):
    response = MagicMock()
    response.status_code = status
    response.json.return_value = payload or {}
    response.text = text
    response.headers = headers or {}
    return response


class ModelResolutionTests(unittest.TestCase):
    def test_ollama_tags_are_mapped_to_groq_model(self):
        with patch.dict(os.environ, {"MW_GROQ_MODEL": "my-groq-model"}):
            self.assertEqual(llm.resolve_model("groq", "qwen3:4b-instruct"), "my-groq-model")
            self.assertEqual(llm.resolve_model("groq", None), "my-groq-model")
        self.assertEqual(llm.resolve_model("groq", "llama-3.3-70b-versatile"), "llama-3.3-70b-versatile")
        self.assertEqual(llm.resolve_model("ollama", None), llm.DEFAULT_OLLAMA_MODEL)

    def test_unknown_backend_is_rejected(self):
        with self.assertRaises(ValueError):
            llm.normalize_backend("sc_ollama")


class GroqClientTests(unittest.TestCase):
    @patch.dict(os.environ, {"GROQ_API_KEY": "test-key"})
    @patch("meterwatch.llm.time.sleep")
    @patch("meterwatch.llm.httpx.Client")
    def test_rate_limit_is_retried(self, client_type, sleep):
        client = client_type.return_value.__enter__.return_value
        ok = _response(payload={"choices": [{"message": {"content": '{"ok": true}'}}]})
        client.post.side_effect = [_response(429, headers={"retry-after": "1"}), ok]
        text = llm.chat(backend="groq", model=None, system_prompt="s", user_prompt="u")
        self.assertEqual(text, '{"ok": true}')
        self.assertEqual(client.post.call_count, 2)
        sleep.assert_called_once()
        body = client.post.call_args.kwargs["json"]
        self.assertEqual(body["response_format"], {"type": "json_object"})

    @patch.dict(os.environ, {"GROQ_API_KEY": "test-key", "MW_GROQ_MODEL": "gpt-oss:20b",
                             "MW_OPENAI_BASE_URL": "http://localhost:11434/v1"})
    @patch("meterwatch.llm.httpx.Client")
    def test_gpt_oss_served_by_ollama_gets_short_reasoning(self, client_type):
        client = client_type.return_value.__enter__.return_value
        client.post.return_value = _response(payload={"choices": [{"message": {"content": "{}"}}]})
        llm.chat(backend="groq", model="gpt-oss:20b", system_prompt="s", user_prompt="u", max_tokens=400)
        self.assertEqual(client.post.call_args.args[0], "http://localhost:11434/v1/chat/completions")
        body = client.post.call_args.kwargs["json"]
        self.assertEqual((body["model"], body["reasoning_effort"]), ("gpt-oss:20b", "low"))
        self.assertEqual(body["max_tokens"], 400 + llm.REASONING_HEADROOM)

    @patch.dict(os.environ, {"GROQ_API_KEY": ""}, clear=False)
    def test_missing_key_is_a_clear_error(self):
        with patch("meterwatch.llm._setting", return_value=None):
            with self.assertRaisesRegex(llm.LLMError, "GROQ_API_KEY"):
                llm.chat(backend="groq", model=None, system_prompt="s", user_prompt="u")

    @patch("meterwatch.llm.chat")
    def test_fallback_tries_next_model(self, chat):
        chat.side_effect = [RuntimeError("down"), "{}"]
        text, used, errors = llm.chat_with_fallback(backend="ollama", models=["a:1", "b:2"], system_prompt="s", user_prompt="u")
        self.assertEqual((text, used), ("{}", "b:2"))
        self.assertEqual(errors[0]["model"], "a:1")


if __name__ == "__main__":
    unittest.main()
