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
