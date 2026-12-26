"""VoXtream3 gets each sentence in its language, and prepares each voice once.

Run from the project folder: python -m unittest discover tests
"""
import sys
import types
import unittest
from unittest import mock
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "workers"))
try:
    import voxtream3_worker as worker
except ImportError:  # an env without the worker's packages
    worker = None

RATE = 24000


@unittest.skipIf(worker is None, "needs torch and espeakng_loader")
class Voxtream3Test(unittest.TestCase):
    def test_language_of_a_sentence(self):
        self.assertEqual(worker.by_language("שלחתי הודעה ב-WhatsApp."), [("he", "שלחתי הודעה ב-WhatsApp.")])
        self.assertEqual(worker.by_language("Good morning."), [("en", "Good morning.")])
        self.assertEqual(worker.by_language("مرحبا، كيف الحال؟"), [("ar", "مرحبا، كيف الحال؟")])

    def test_arabic_inside_hebrew(self):
        pieces = worker.by_language("אמר לי صباح الخير והלך.")
        self.assertEqual([language for language, _ in pieces], ["he", "ar", "he"])
        self.assertEqual("".join(piece for _, piece in pieces), "אמר לי صباح الخير והלך.")

    def test_nothing_to_read(self):
        self.assertEqual(worker.by_language("..."), [])

    def test_long_recording_ends_on_a_pause(self):
        speech = 0.3 * np.sin(np.arange(RATE * 30) / 20).astype(np.float32)
        speech[int(8.0 * RATE):int(8.5 * RATE)] = 0
        clip = worker.end_on_pause(speech, RATE)
        self.assertAlmostEqual(len(clip) / RATE, 8.8, delta=0.05)
        self.assertEqual(abs(clip[-RATE // 4:]).max(), 0)

    def test_short_recording_is_kept_whole(self):
        clip = worker.end_on_pause(np.ones(RATE * 8, dtype=np.float32), RATE)
        self.assertEqual(len(clip), int(RATE * 8.3))

    def test_prefix_of_an_english_word_has_no_stress(self):
        model = types.SimpleNamespace(phonemize=lambda text: text)
        with mock.patch.object(worker.hebrew_phonemes, "load", lambda name: model):
            reader = worker.HebrewReader("renikud")
        self.assertEqual(reader.phonemize("hodaʔˈa bˈe-WhatsApp ʔetmˈol"), "hodaʔˈa be-WhatsApp ʔetmˈol")
        self.assertEqual(reader.phonemize("tˈel-ʔavˈiv"), "tˈel-ʔavˈiv")

    def test_the_words_of_a_year_become_one(self):
        for year in ("אלפיים עשרים ושבע", "באלפיים ועשר", "אלפיים ותשעה עשר", "מאלפיים ותשע עשרה",
                     "אלף תשע מאות ארבעים ושמונה", "אלף תשע מאות וחמישים", "ואלף ארבע מאות תשעים ושתיים"):
            self.assertEqual(worker.join_years(f"לפני {year}, או אחרי."), f"לפני {year.replace(' ', '-')}, או אחרי.")

    def test_two_years(self):
        self.assertEqual(worker.join_years("בין אלפיים ותשע עשרה עד אלפיים עשרים ושלוש"),
                         "בין אלפיים-ותשע-עשרה עד אלפיים-עשרים-ושלוש")

    def test_other_numbers_are_left_alone(self):
        for text in ("אלפיים שלוש מאות וארבעים חברים", "שנים עשר אלף ארבע מאות שישים ושבע תינוקות",
                     "עשרים ושבעה אלף ושלוש מאות", "אלפיים איש", "אחת שתיים שלוש", "אלף שקלים",
                     "מיליון שמונה מאות וחמישים אלף", "אלפיים, עשרים ושבע", "אלפיים ושבעים אלף"):
            self.assertEqual(worker.join_years(text), text)

    def test_a_joined_year_keeps_its_last_stress(self):
        """The model reads the words apart (joined, KolAI drops a vowel), and only the sounds are joined."""
        given = []
        model = types.SimpleNamespace(
            phonemize=lambda text: given.append(text) or " ".join("ˈ" + word for word in text.split()))
        with mock.patch.object(worker.hebrew_phonemes, "load", lambda name: model):
            reader = worker.HebrewReader("renikud")
        self.assertEqual(reader.phonemize("גרנו בתל-אביב באלפיים-עשרים-ושבע, ליד הים."),
                         "ˈגרנו ˈבתל-אביב באלפיים-עשרים-ˈושבע, ˈליד ˈהים.")
        self.assertEqual(given, ["גרנו בתל-אביב באלפיים עשרים ושבע, ליד הים."])

    def test_a_year_reaches_the_model_as_one_word(self):
        b = worker.Voxtream3Backend()
        b.voices, b.prompts = {"v": "v.wav"}, {("v", True): object()}
        b._use_phonemes = lambda name: None
        given = []
        b.generator = types.SimpleNamespace(
            generate_stream=lambda text, **_: given.append(text) or iter([(np.ones(RATE, np.float32), 0.0)]),
            config=types.SimpleNamespace(max_audio_length_ms=0))
        b.synthesize("לפני אלפיים עשרים ושבע.", "v", 1.0)
        self.assertEqual(given, ["לפני אלפיים-עשרים-ושבע."])

    def test_each_voice_is_prepared_once_per_clean_setting(self):
        b = worker.Voxtream3Backend()
        b.voices = {"v": "v.wav"}
        made = []
        b._encode = lambda path, clean: made.append(clean) or object()
        b._use_phonemes = lambda name: None
        tone = 0.3 * np.sin(np.arange(RATE) / 20).astype(np.float32)
        b.generator = types.SimpleNamespace(generate_stream=lambda **_: iter([(tone, 0.0)]),
                                            config=types.SimpleNamespace(max_audio_length_ms=0))
        for clean in (True, True, False):
            b.synthesize("שלום לכולם", "v", 1.0, clean=clean)
        self.assertEqual(made, [True, False])
        b.remove_voice("v")
        self.assertEqual(b.prompts, {})

    def test_speed(self):
        b = worker.Voxtream3Backend()
        b.voices, b.prompts = {"v": "v.wav"}, {("v", True): object()}
        b._use_phonemes = lambda name: None
        tone = 0.3 * np.sin(np.arange(RATE * 4) / 20).astype(np.float32)
        b.generator = types.SimpleNamespace(generate_stream=lambda **_: iter([(tone, 0.0)]),
                                            config=types.SimpleNamespace(max_audio_length_ms=0))
        for speed in (1.0, 1.2):
            seconds = len(b.synthesize("שלום לכולם", "v", speed)) / RATE
            self.assertAlmostEqual(seconds, 4 / speed, delta=0.1)


if __name__ == "__main__":
    unittest.main()
