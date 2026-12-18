"""Text chat answer step: only sources about the same device or app and the same problem
count (CHAT_ANSWER_PROMPT). Retrieval, ANSWER_PROMPT (screenshot and voice) and routing
are unchanged. No network, no model."""

import hashlib
import unittest
from unittest import mock

from main import answer_question, assistant
from main.answer_question import ANSWER_PROMPT, CHAT_ANSWER_PROMPT, NO_ANSWER, NO_ANSWER_EN, SAME_PROBLEM_RULE

# sha256 of ANSWER_PROMPT's system text as of 2026-12-17, when the chat rule was added beside it.
ANSWER_PROMPT_SHA256 = "d569df1b5a67ec297a95dbff63aceef7d8b3f00dad5a9c862de36802df1e88fc"

KEYBOARD_DE = "Was soll ich prüfen, wenn meine Tastatur nicht funktioniert?"
WIFI_HIT = {"text": "Turn Airplane mode off. Select Disconnect and connect again.",
            "metadata": {"source": "FAQ-003.md", "heading": "FAQ-003.2 — Safe employee checks"}, "distance": 0.6}


def system_text(prompt):
    return prompt.messages[0].prompt.template


class ChatPromptTest(unittest.TestCase):
    def test_answer_prompt_is_unchanged(self):
        digest = hashlib.sha256(system_text(ANSWER_PROMPT).encode("utf-8")).hexdigest()
        self.assertEqual(digest, ANSWER_PROMPT_SHA256)
        self.assertNotIn(SAME_PROBLEM_RULE, system_text(ANSWER_PROMPT))

    def test_chat_prompt_is_answer_prompt_plus_rule_before_no_answer(self):
        chat = system_text(CHAT_ANSWER_PROMPT)
        self.assertEqual(chat.replace(SAME_PROBLEM_RULE, "", 1), system_text(ANSWER_PROMPT))
        self.assertLess(chat.index(SAME_PROBLEM_RULE), chat.index("- Wenn die Auszüge die Frage nicht beantworten"))
        for word in ("Gerät", "Anwendung", "dasselbe Problem", "device or", "no-answer sentence"):
            self.assertIn(word, SAME_PROBLEM_RULE)
        # the no-answer sentences and the reply-language rule stay as they were
        for kept in (NO_ANSWER, NO_ANSWER_EN, "Reply language: only the user's original question decides it", "{context}"):
            self.assertIn(kept, chat)
        self.assertEqual(CHAT_ANSWER_PROMPT.input_variables, ANSWER_PROMPT.input_variables)


class ChainChoiceTest(unittest.TestCase):
    """run_rag: no question (text chat, RAG gate) -> chat chain; a question (screenshot,
    voice) -> the ANSWER_PROMPT chain. Retrieval uses the message either way."""

    def run_rag(self, *args, **kwargs):
        main_chain, chat_chain, searched = mock.Mock(), mock.Mock(), []
        main_chain.invoke.return_value = "Reconnect.\nQUELLEN: 1"
        chat_chain.invoke.return_value = f"{NO_ANSWER}\nQUELLEN: keine"
        bot = assistant.Assistant.__new__(assistant.Assistant)  # no model, no settings
        bot.api_key = "test"
        with mock.patch.object(assistant.Assistant, "_rag_parts", return_value=("collection", "rewriter", main_chain)), \
                mock.patch.object(assistant.Assistant, "_chat_answer_chain", return_value=chat_chain), \
                mock.patch.object(assistant, "rewrite", lambda rewriter, text: searched.append(text) or "query"), \
                mock.patch.object(assistant, "retrieve", return_value=[WIFI_HIT]):
            result = bot.run_rag(*args, **kwargs)
        return main_chain, chat_chain, searched, result

    def test_text_chat_uses_chat_chain_and_returns_the_no_answer(self):
        main_chain, chat_chain, searched, result = self.run_rag(KEYBOARD_DE)
        main_chain.invoke.assert_not_called()
        self.assertEqual(chat_chain.invoke.call_args.args[0]["question"], KEYBOARD_DE)
        self.assertEqual(searched, [KEYBOARD_DE])  # retrieval unchanged
        self.assertEqual((result["answer"], result["sources"]), (NO_ANSWER, []))
        self.assertEqual(result["retrieved"], ["FAQ-003.md — FAQ-003.2 — Safe employee checks"])

    def test_screenshot_and_voice_question_keep_answer_prompt_chain(self):
        main_chain, chat_chain, searched, result = self.run_rag("No Internet, secured", question="QUOTED")
        chat_chain.invoke.assert_not_called()
        self.assertEqual(main_chain.invoke.call_args.args[0]["question"], "QUOTED")
        self.assertEqual(searched, ["No Internet, secured"])
        self.assertEqual(result["sources"], ["FAQ-003.md — FAQ-003.2 — Safe employee checks"])

    def test_chat_chain_is_built_from_chat_prompt_once(self):
        bot = assistant.Assistant.__new__(assistant.Assistant)
        bot.llm, bot._chat_chain = mock.MagicMock(), None
        with mock.patch.object(assistant, "CHAT_ANSWER_PROMPT") as prompt:
            first = bot._chat_answer_chain()
            second = bot._chat_answer_chain()
        self.assertIs(first, second)
        prompt.__or__.assert_called_once_with(bot.llm)


class HandleMessageTest(unittest.TestCase):
    def test_rag_route_passes_no_separate_question(self):
        bot = assistant.Assistant.__new__(assistant.Assistant)
        with mock.patch.object(assistant.Assistant, "route", return_value="rag"), \
                mock.patch.object(assistant.Assistant, "run_rag", return_value={"answer": NO_ANSWER}) as run_rag:
            result = bot.handle_message(KEYBOARD_DE)
        run_rag.assert_called_once_with(KEYBOARD_DE)
        self.assertEqual(result, {"path": "rag", "answer": NO_ANSWER})

    def test_other_routes_unchanged(self):
        bot = assistant.Assistant.__new__(assistant.Assistant)
        with mock.patch.object(assistant.Assistant, "route", return_value="priority"), \
                mock.patch.object(assistant.Assistant, "run_rag") as run_rag, \
                mock.patch.object(assistant.Assistant, "run_tool", return_value={"answer": "P3", "tool_calls": []}):
            result = bot.handle_message("Meine Tastatur funktioniert nicht.")
        run_rag.assert_not_called()
        self.assertEqual(result["path"], "priority")


if __name__ == "__main__":
    unittest.main()
