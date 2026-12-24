"""VoXtream3 gets each sentence in its language, and reads at the other engines' pace.

Run from the project folder: python -m unittest discover tests
"""
import sys
import types
import unittest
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
        speech[int(17.0 * RATE):int(17.5 * RATE)] = 0
        clip = worker.end_on_pause(speech, RATE)
        self.assertAlmostEqual(len(clip) / RATE, 17.8, delta=0.05)
        self.assertEqual(abs(clip[-RATE // 4:]).max(), 0)

    def test_short_recording_is_kept_whole(self):
        clip = worker.end_on_pause(np.ones(RATE * 8, dtype=np.float32), RATE)
        self.assertEqual(len(clip), int(RATE * 8.3))

    def test_pace(self):
        b = worker.Voxtream3Backend()
        b.voices, b.prompts = {"v": "v.wav"}, {"v": object()}
        tone = 0.3 * np.sin(np.arange(RATE * 4) / 20).astype(np.float32)
        b.generator = types.SimpleNamespace(generate_stream=lambda **_: iter([(tone, 0.0)]),
                                            config=types.SimpleNamespace(max_audio_length_ms=0))
        for speed in (1.0, 1.2):
            seconds = len(b.synthesize("שלום לכולם", "v", speed)) / RATE
            self.assertAlmostEqual(seconds, 4 / worker.PACE / speed, delta=0.1)


if __name__ == "__main__":
    unittest.main()
