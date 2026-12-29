"""Auto voices: each sentence goes to the engine chosen for its language.

Run from the project folder: python -m unittest discover tests
"""
import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from auto_voice import AutoEngine, split_languages  # noqa: E402


def fake(name, voices=(), builtin=(), custom=True, **flags):
    return types.SimpleNamespace(name=name, label=name.title(), custom_voices=custom, voices=[*builtin, *voices],
                                 builtin_voices=set(builtin), option_specs=[], **flags)


def auto(saved=None):
    mine = ["Tamer"]
    engines = {e.name: e for e in (
        fake("lightblue", mine, ["noa", "daniel"]), fake("bluev3", mine, ["noa", "daniel"], reads_stress=True),
        fake("kokoro", [], ["heart"], custom=False), fake("pokka", mine, ["female"], no_hebrew=True, arabic_first=True),
        fake("breeze", mine, ["default"], english_only=True), fake("harf", mine, ["female", "male"], arabic_first=True))}
    engines["auto"] = AutoEngine(engines, saved or {})
    return engines["auto"]


def route(text, engine=None, options=None):
    return [(e, t, j) for e, t, j in (engine or auto()).route(text, options)[0]]


class SplitTest(unittest.TestCase):
    def test_language_of_each_sentence(self):
        self.assertEqual([(lang, text) for lang, text, _ in split_languages("שלום לכם. مرحبا كيفك؟ Good morning! 250.")],
                         [("he", "שלום לכם. "), ("ar", "مرحبا كيفك؟ "), ("en", "Good morning! "), (None, "250.")])

    def test_english_words_stay_in_their_sentence(self):
        for text, lang in (("שלחתי לך ב-WhatsApp את Final Report", "he"), ("بعتلك رسالة على WhatsApp اليوم", "ar"),
                           ("WhatsApp זה נוח", "he")):
            self.assertEqual([p[0] for p in split_languages(text)], [lang])

    def test_a_mixed_sentence_is_cut_where_the_language_changes(self):
        parts = split_languages('הוא אמר לי "صباح الخير يا صديقي" והלך 5 דקות.')
        self.assertEqual([(lang, text.strip()) for lang, text, _ in parts],
                         [("he", "הוא אמר לי"), ("ar", '"صباح الخير يا صديقي"'), ("he", "והלך 5 דקות.")])
        self.assertEqual([joint for *_, joint in parts], [None, "inside", "inside"])

    def test_nothing_is_lost(self):
        text = "שלום 5.\n\nمرحبا, WhatsApp 3!\nhello (שלום) طيب... 7"
        self.assertEqual("".join(p[1] for p in split_languages(text)), text)


class RouteTest(unittest.TestCase):
    def test_hebrew_and_arabic_go_to_their_engines(self):
        self.assertEqual(route("שלום לכם. مرحبا كيفك؟"), [("bluev3", "שלום לכם.", None), ("pokka", "مرحبا كيفك؟", "sentence")])

    def test_text_in_one_language_stays_whole(self):
        """So it reads, and is cached and split, exactly as with the engine itself."""
        text = "שלום לכם. מה שלומכם?\n\nיופי, 250 שקל. OK."
        self.assertEqual(route(text), [("bluev3", text, None)])

    def test_english_follows_the_sentence_before_it(self):
        self.assertEqual([e for e, *_ in route("Hello. مرحبا كيفك؟ Good morning. שלום. Bye.")], ["bluev3", "pokka", "bluev3"])

    def test_english_continues_across_calls(self):
        """A pause marker or a new speaker's line starts a new call."""
        engine = auto()
        _, last = engine.route("مرحبا كيفك؟")
        self.assertEqual([e for e, *_ in engine.route("Good morning.", last=last)[0]], ["pokka"])

    def test_english_can_have_its_own_engine(self):
        self.assertEqual([e for e, *_ in route("שלום. Good morning. 250.", auto({"english": "breeze"}))],
                         ["bluev3", "breeze", "bluev3"])  # a number alone becomes Hebrew words, which Breeze can't read

    def test_a_number_alone_follows_its_neighbour(self):
        self.assertEqual([e for e, *_ in route("مرحبا كيفك؟ 250.")], ["pokka"])

    def test_line_breaks_keep_their_pause(self):
        self.assertEqual([j for *_, j in route("שלום\nمرحبا\n\nשלום")], [None, "line", "paragraph"])


class ChoiceTest(unittest.TestCase):
    def test_choices_are_engines_that_can_read_it_with_your_voice(self):
        specs = {s["key"]: s for s in auto().option_specs}
        self.assertEqual(specs["hebrew"]["choices"], ["bluev3", "lightblue"])
        self.assertEqual(specs["arabic"]["choices"], ["pokka", "harf"])
        self.assertEqual(specs["english"]["choices"][:2], ["same", "bluev3"])
        self.assertEqual((specs["hebrew"]["default"], specs["arabic"]["default"], specs["english"]["default"]), ("bluev3", "pokka", "same"))
        self.assertEqual(specs["arabic"]["labels"]["harf"], "Harf")

    def test_saved_and_requested_choices(self):
        engine = auto({"arabic": "harf"})
        self.assertEqual([e for e, *_ in route("مرحبا", engine)], ["harf"])
        self.assertEqual([e for e, *_ in route("مرحبا", engine, {"arabic": "pokka"})], ["pokka"])

    def test_an_engine_that_is_gone_falls_back(self):
        self.assertEqual([e for e, *_ in route("مرحبا", auto({"arabic": "voxtream3"}))], ["pokka"])

    def test_voices_are_those_every_chosen_engine_has(self):
        self.assertEqual(auto().voices, ["female", "Tamer"])  # Pokka has no male voice of its own
        self.assertEqual(auto({"arabic": "harf"}).voices, ["female", "male", "Tamer"])

    def test_voice_in_each_engine(self):
        engine = auto()
        self.assertEqual(engine.voice_in("bluev3", "Tamer"), "bluev3/Tamer")
        self.assertEqual(engine.voice_in("bluev3", "female"), "bluev3/noa")
        self.assertEqual(engine.voice_in("pokka", "female"), "pokka/female")

    def test_not_offered_without_both_languages(self):
        self.assertFalse(AutoEngine({"bluev3": fake("bluev3")}, {}).available())
        self.assertTrue(auto().available())


if __name__ == "__main__":
    unittest.main()
