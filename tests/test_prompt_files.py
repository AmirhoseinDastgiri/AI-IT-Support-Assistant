"""Prompt separation is a byte-for-byte refactor, without model/network calls."""
import hashlib
import unittest

from main import answer_question, assistant, priority_extract, priority_tool, search_chunks, sla_tool
from tickets import ai_hint, ai_hint_frozen, screenshot_search, ticket_sla_tool, ticket_tool, voice_search


class PromptPreservationTest(unittest.TestCase):
    def test_original_prompt_fingerprints(self):
        # SHA-256 captured from all pre-extraction module constants, after
        # rendering any configuration constants.
        values = (
            ("assistant.ROUTER_PROMPT", assistant.ROUTER_PROMPT, "1a50ac42fa1af955fcac83cbd7357dd177b430893b5ee411647996499451177e"),
            ("assistant.MISSING_INPUT_RULE", assistant.MISSING_INPUT_RULE, "ec80188524110cca728bafc270d1e2c7cee42d74731bdc5f47dfc896285435b3"),
            ("answer_question.ANSWER_PROMPT.messages[0].prompt.template", answer_question.ANSWER_PROMPT.messages[0].prompt.template, "d569df1b5a67ec297a95dbff63aceef7d8b3f00dad5a9c862de36802df1e88fc"),
            ("answer_question.SAME_PROBLEM_RULE", answer_question.SAME_PROBLEM_RULE, "8caf5bc2f881941b6fbbb74f29df36670e0b03aad6487b376bdd4159a9d34903"),
            ("search_chunks.REWRITE_PROMPT.messages[0].prompt.template", search_chunks.REWRITE_PROMPT.messages[0].prompt.template, "2a36affad5fab5b2f6e464fdc64af22799c5b5a5fc4fb735d65d896d95cc8b41"),
            ("priority_extract.EXTRACT_PROMPT", priority_extract.EXTRACT_PROMPT, "5939f44d67e22fcbca5a723aaed69b9664cebc998e0a918750f46f8f993cbdcd"),
            ("priority_tool.SYSTEM_PROMPT", priority_tool.SYSTEM_PROMPT, "2aea261a2034bbc76d31a8c7f740f6f3873fae94ae426ce7094719ea698e80b0"),
            ("sla_tool.SYSTEM_PROMPT", sla_tool.SYSTEM_PROMPT, "82d8376d34651653711f071cc263cd3154d4a7dcf0f60bd41de1a74ba486f821"),
            ("ticket_tool.SYSTEM_PROMPT", ticket_tool.SYSTEM_PROMPT, "a84374715c626bd1576c945c577531e2e13871ba51ab3edc895e906697c73597"),
            ("ticket_sla_tool.SYSTEM_PROMPT_ADDITION", ticket_sla_tool.SYSTEM_PROMPT_ADDITION, "5d1c3afaac49f64971ebc2027fa0615f526913cb2d447b3eb0ad0f26fd7929db"),
            ("ai_hint.SYSTEM_PROMPT", ai_hint.SYSTEM_PROMPT, "cb98d12fca46b777fc5d55ce745ebcf68ef432609a3422a521ed569f07e9c37e"),
            ("ai_hint_frozen.BASE_PROMPT", ai_hint_frozen.BASE_PROMPT, "ea751db0421b4a214743b561ff2eae857c6d21c5e21837118255c32378c0e9f2"),
            ("ai_hint_frozen.CONFLICT_RULE", ai_hint_frozen.CONFLICT_RULE, "c502ddc0062413c9aedb8071c78594aad4537ae75e57b9a290212d6321a29893"),
            ("screenshot_search.ANSWER_QUESTIONS['en']", screenshot_search.ANSWER_QUESTIONS['en'], "8b1d0ce2072a69ea876e5022832942938ee40b3d1e83ec72c17b62a2b4f483e1"),
            ("screenshot_search.ANSWER_QUESTIONS['de']", screenshot_search.ANSWER_QUESTIONS['de'], "31b6c89f41e1b35dae6abdf974a9a6c97037613d39f7059fa053077e5c6504c7"),
            ("voice_search.ANSWER_QUESTIONS['en']", voice_search.ANSWER_QUESTIONS['en'], "c416f9738587cad63dfb8cb13d82b2603e931f852949228112269b1b7376e548"),
            ("voice_search.ANSWER_QUESTIONS['de']", voice_search.ANSWER_QUESTIONS['de'], "2628bf248dd5b264c220a89ac14517f2c6e9a37c341ff1e4367c1405c2422212"),
        )
        for name, value, expected in values:
            with self.subTest(prompt=name):
                self.assertEqual(hashlib.sha256(value.encode("utf-8")).hexdigest(), expected)

    def test_rag_and_rewrite_message_templates(self):
        question = "What does {ticket_id} mean?"
        context = "Quoted document text {not_a_template}"
        messages = search_chunks.REWRITE_PROMPT.format_messages(question=question)
        self.assertEqual([msg.type for msg in messages], ["system", "human"])
        self.assertEqual(messages[1].content, question)
        for prompt in (answer_question.ANSWER_PROMPT, answer_question.CHAT_ANSWER_PROMPT):
            with self.subTest(prompt=prompt):
                messages = prompt.format_messages(question=question, context=context)
                self.assertEqual([msg.type for msg in messages], ["system", "human"])
                self.assertEqual(messages[1].content, question)
                self.assertTrue(messages[0].content.endswith(context))
                self.assertIn(answer_question.NO_ANSWER, messages[0].content)
                self.assertIn(answer_question.NO_ANSWER_EN, messages[0].content)

    def test_ocr_and_voice_keep_text_as_data(self):
        data = "  <special>{raw}</special>  "
        for module, tag in ((screenshot_search, screenshot_search.SCREEN_TAG),
                            (voice_search, voice_search.VOICE_TAG)):
            for language in ("en", "de"):
                with self.subTest(module=module.__name__, language=language):
                    result = module.answer_question(data, language)
                    quoted = data.strip().replace("<", "\u2039").replace(">", "\u203a")
                    self.assertIn(f"<{tag}>\n{quoted}\n</{tag}>", result)


if __name__ == "__main__":
    unittest.main()
