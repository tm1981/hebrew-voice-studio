"""Breeze is stopped when a reading runs on past its text, and reads that sentence again.

Run from the project folder: python -m unittest discover tests
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "workers"))
try:
    import torch  # noqa: F401
except ImportError:  # an env without the worker's packages
    worker = None
else:
    import breeze_worker as worker

SLOW = "Speak very slowly and sadly, with long pauses."


def seconds(text, instruction=""):
    return worker.frame_limit(text, instruction) / worker.FRAMES_PER_SECOND


@unittest.skipIf(worker is None, "needs torch")
class LimitTest(unittest.TestCase):
    def test_leaves_room_for_the_longest_good_readings(self):
        """The longest of 4 to 6 readings of each, in three voices (RTX 5090)."""
        for text, instruction, longest in (
                ("Yes.", "", 1.0), ("Okay, thanks!", "", 2.5), ("Okay, thanks!", SLOW, 4.8),
                ("Today we will talk about the weather in the northern part of the country.", "", 5.1),
                ("Today we will talk about the weather in the northern part of the country.", SLOW, 18.2),
                ("Call 054-7712345 before 17:30.", "", 8.2), ("Call 054-7712345 before 17:30.", SLOW, 15.3),
                ("It cost $4,250,775 in 2026.", "", 9.1), ("The FBI, NASA, IBM and the BBC.", "", 5.4),
                ("谢谢你。", "", 2.6), ("今天天气很好，我们一起去公园散步吧。", SLOW, 16.4)):
            with self.subTest(text=text, instruction=instruction):
                self.assertGreater(seconds(text, instruction), 1.4 * longest)

    def test_a_short_sentence_cannot_run_for_a_minute(self):
        self.assertLess(seconds("It cost $4,250,775 in 2026."), 20)  # one reading babbled for 82 s
        self.assertLess(seconds("Hello, how are you today?"), 10)

    def test_never_above_the_models_own_limit(self):
        self.assertEqual(worker.frame_limit("word " * 2000, ""), worker.MAX_NEW_TOKENS)


@unittest.skipIf(worker is None, "needs torch")
class RetakeTest(unittest.TestCase):
    def read(self, takes, text="Hello, how are you today?", seed=7):
        """takes: for each take, how many frames the model would make if nothing stopped it."""
        backend, self.seeds = worker.BreezeBackend(fast=False), []

        def take(request, seed, frames, **settings):
            self.seeds.append(seed)
            made = min(takes[len(self.seeds) - 1], frames)
            return np.full(made, len(self.seeds), dtype=np.float32), made < frames

        backend._take = take
        return backend.synthesize(text, "default", 1.0, seed=seed)

    def test_good_reading_is_kept(self):
        self.assertEqual(list(self.read([30])), [1] * 30)
        self.assertEqual(self.seeds, [7])

    def test_reading_that_runs_on_is_read_again(self):
        self.assertEqual(list(self.read([1000, 30])), [2] * 30)
        self.assertEqual(self.seeds, [7, 8])  # the same seed gives the same takes

    def test_gives_up_after_the_retakes(self):
        audio = self.read([1000] * 9)
        self.assertEqual(len(self.seeds), 1 + worker.RETAKES)
        self.assertEqual(len(audio), worker.frame_limit("Hello, how are you today?", ""))

    def test_very_long_text_is_not_read_again(self):
        """It stops at the model's own limit because of its length, not because it ran on."""
        self.read([9999], text="word " * 2000)
        self.assertEqual(len(self.seeds), 1)


if __name__ == "__main__":
    unittest.main()
