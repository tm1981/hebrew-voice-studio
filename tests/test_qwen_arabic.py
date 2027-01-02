"""Qwen3-TTS Arabic: dialect and emotion tags, its own voice files, and sampling in the fast decoder.

Run from the project folder: python -m unittest discover tests
"""
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
import numpy as np  # noqa: E402

sys.path[:0] = [str(ROOT), str(ROOT / "workers")]
import auto_voice  # noqa: E402
import engines  # noqa: E402

try:
    import torch
except ImportError:  # an env without the worker's packages
    torch = worker = None
else:
    import qwen_arabic_worker as worker
    import qwen_fast
    import qwen_worker


@unittest.skipIf(worker is None, "needs torch")
class WorkerTest(unittest.TestCase):
    def test_tags_come_in_the_order_the_model_learned(self):
        self.assertEqual(worker.tags("levantine", "", "4 بنات"), "<|dia_lev|>")
        self.assertEqual(worker.tags("palestinian", "sadness", "مرحبا"), "<|dia_pal|><|emo_sadness|>")

    def test_english_text_has_no_dialect(self):
        self.assertEqual(worker.tags("levantine", "anger", "Good morning."), "<|emo_anger|>")

    def test_standard_arabic_has_no_dialect_tag(self):
        self.assertEqual(worker.tags("standard", "awe", "مرحبا"), "<|emo_awe|>")

    def test_every_choice_in_the_settings_has_a_tag(self):
        specs = {s["key"]: s for s in engines.WORKER_OPTIONS["qwenarabic"]}
        self.assertEqual(set(specs["dialect"]["choices"]), set(worker.DIALECTS))
        self.assertEqual(specs["dialect"]["default"], "levantine")
        self.assertEqual(set(specs["emotion"]["choices"]) - {""}, set(worker.EMOTIONS))

    def read(self, *takes):
        """What synthesize gives when the model's readings are `takes`, and how many it made."""
        backend, made = worker.QwenArabicBackend(), iter(takes)
        count = []
        backend.voices["me"] = None
        backend.tts = types.SimpleNamespace(
            _tokenize_texts=lambda texts: texts, _build_instruct_text=str,
            generate_voice_clone=lambda **_: (count.append(1) or [next(made)], 24000))
        return backend.synthesize("مرحبا كيفك اليوم يا صديقي", "me", 1.0), len(count)

    @staticmethod
    def sound(*parts):
        """(seconds, loudness) parts, one after another."""
        return np.concatenate([np.full(int(s * 24000), v, np.float32) for s, v in parts])

    def test_a_reading_that_stalls_in_silence_is_made_again(self):
        """It went silent for 3 to 6 s in the middle of a sentence, then read on."""
        good = self.sound((1, 0.2), (0.5, 0), (1, 0.2))
        audio, count = self.read(self.sound((1, 0.2), (4, 0), (1, 0.2)), good)
        self.assertEqual(count, 2)
        np.testing.assert_array_equal(audio, good)

    def test_a_stall_left_after_every_try_is_shortened(self):
        stalled = self.sound((1, 0.2), (4, 0), (1, 0.2))
        audio, count = self.read(stalled, stalled, stalled)
        self.assertEqual(count, worker.TRIES)
        self.assertAlmostEqual(len(audio) / 24000, 2 + worker.PAUSE, delta=0.1)
        self.assertAlmostEqual(float((audio > 0.1).sum()) / 24000, 2, delta=0.01)  # all the speech is there

    def test_voices_are_kept_apart_from_qwentts_he(self):
        """The two models have their own speaker encoders."""
        self.assertNotEqual(worker.QwenArabicBackend.cache_suffix, qwen_worker.QwenBackend.cache_suffix)


@unittest.skipIf(torch is None, "needs torch")
class SamplingTest(unittest.TestCase):
    def picker(self, **values):
        fast = qwen_fast.FastTalker.__new__(qwen_fast.FastTalker)
        for key, value in values.items():
            setattr(fast, key, value)
        return fast

    def test_draws_follow_the_probabilities_of_the_top_50(self):
        torch.manual_seed(0)
        logits = torch.full((1, 200), -2.0)
        logits[0, 3], logits[0, 9] = 2.0, 1.0
        logits[0, 100:] = -9.0  # below the top 50
        logits[0, 10:60] = -4.0
        fast, draws = self.picker(sampling=True, noise=torch.zeros(1, 200)), torch.zeros(200)
        for _ in range(4000):
            fast._new_noise()
            draws[fast._pick(logits, 0, torch.tensor(0.8))] += 1
        kept = logits[0].masked_fill(logits[0] < logits[0].topk(50).values[-1], float("-inf"))
        expected = torch.softmax(kept / 0.8, 0)
        self.assertLess(float((draws / 4000 - expected).abs().max()), 0.03)
        self.assertEqual(float(draws[expected == 0].sum()), 0)

    def test_a_repeated_token_is_less_likely(self):
        fast = self.picker(sampling=True, noise=torch.zeros(1, 60), penalty=torch.tensor(2.0), temperature=torch.tensor(1.0),
                           seen=torch.zeros(1, 60, dtype=torch.bool))
        logits = torch.zeros(1, 60)
        logits[0, 5], logits[0, 6] = 3.0, 2.0
        self.assertEqual(fast._pick_token(logits).item(), 5)
        fast.seen[0, 5] = True
        self.assertEqual(fast._pick_token(logits).item(), 6)

    def test_greedy_takes_the_likeliest(self):
        logits = torch.tensor([[0.0, 4.0, 1.0]])
        self.assertEqual(self.picker(sampling=False)._pick_token(logits).item(), 1)


class EngineTest(unittest.TestCase):
    def test_reads_arabic_first_and_can_be_autos_arabic_engine(self):
        info = engines.WORKER_INFO["qwenarabic"]
        with mock.patch.object(engines.RemoteEngine, "_python", return_value=ROOT):
            engine = engines.RemoteEngine("qwenarabic", "Qwen3-TTS Arabic", "qwentts", "qwen_arabic_worker.py", 1, 1, info)
        self.assertTrue(engine.arabic_first)
        self.assertIn("qwenarabic", auto_voice.ARABIC_ENGINES)
        self.assertIn("qwenarabic", [w[0] for w in engines.WORKERS])


if __name__ == "__main__":
    unittest.main()
