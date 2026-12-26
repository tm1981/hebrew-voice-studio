"""Kokoro reads Hebrew with the app's pronunciation models, and English with espeak.

Run from the project folder: python -m unittest discover tests
"""
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    import engines
except ImportError:  # an env without the app's packages
    engines = None


class FakeG2P:
    """Marks what it was given, by which model."""

    def __init__(self, name):
        self.name = name

    def phonemize(self, text):
        return f"<{self.name}:{text.strip()}>"

    def vocalize(self, text):
        return f"{self.name}:{text}"


@unittest.skipIf(engines is None, "needs the voice env")
class KokoroTest(unittest.TestCase):
    def setUp(self):
        self.engine = e = engines.KokoroEngine.__new__(engines.KokoroEngine)  # without loading the model
        e.lock, e.sample_rate, e.voices = threading.Lock(), 24000, {"heart": np.zeros(3, np.float32)}
        e.kokoro = mock.Mock()
        e.kokoro.create.return_value = (np.zeros(10, np.float32), 24000)
        e.kokoro.tokenizer.phonemize = lambda text, language: f"[{text}]"
        self.niqqud = []

        def load(name, niqqud=None):
            self.niqqud.append(niqqud)
            return FakeG2P(name)

        patch = mock.patch.object(engines.hebrew_phonemes, "load", load)
        patch.start()
        self.addCleanup(patch.stop)

    def said(self, text, **options):
        self.engine.synthesize(text, "heart", 1.0, **options)
        return self.engine.kokoro.create.call_args.args[0]

    def test_the_chosen_model_decides(self):
        self.assertEqual(self.said("שלום"), "<renikud:שלום>")
        self.assertEqual(self.said("שלום", phonemes="kolai"), "<kolai:שלום>")

    def test_typed_niqqud_decides_a_word(self):
        self.said("סַפָּר")
        self.assertEqual(set(self.niqqud), {"use"})

    def test_english_words_go_to_espeak(self):
        self.assertEqual(self.said("שלחתי WhatsApp אתמול"), "<renikud:שלחתי> [WhatsApp] <renikud:אתמול>")

    def test_a_prefix_belongs_to_the_english_word(self):
        """The model sees the English word after the prefix: without it, "מ-" was read "ma" and "ב-" "ba"."""
        model = mock.Mock(phonemize=lambda text: text.replace("ב-W", "bˈe-W").replace("ב-", "bˈa-"))
        with mock.patch.object(engines.hebrew_phonemes, "load", lambda name, niqqud=None: model):
            self.assertEqual(self.said("שלחתי ב-WhatsApp אתמול"), "שלחתי be[WhatsApp] אתמול")

    def test_a_hyphen_parts_words(self):
        """The voice has no sound for "-" and would run the two words together."""
        self.assertEqual(self.said("תל-אביב"), "<renikud:תל אביב>")

    def test_the_niqqud_shown_is_the_one_read(self):
        self.assertEqual(self.engine.diacritize("שלום", phonemes="kolai"), "kolai:שלום")

    def test_there_are_voices_that_differ(self):
        styles = {v: np.full(3, i, np.float32) for i, v in enumerate(("af_heart", "bf_emma", "am_michael", "am_puck",
                                                                     "am_onyx", "bm_lewis", "bf_alice"))}
        with mock.patch.object(engines.np, "load", lambda path: {**styles, "he_shaul": np.zeros(3, np.float32)}):
            voices = self.engine._extra_voices()
        for name, style in (("puck", "am_puck"), ("onyx", "am_onyx"), ("lewis", "bm_lewis"), ("alice", "bf_alice")):
            np.testing.assert_array_equal(voices[name], styles[style])

    def test_bella_is_gone(self):
        """She sounded exactly like Heart, alone and blended with Shaul."""
        self.assertEqual([name for name in engines.KokoroEngine.EXTRA_VOICES if "bella" in name], [])

    def test_the_setting_is_offered(self):
        self.assertIn("phonemes", [spec["key"] for spec in engines.KokoroEngine.option_specs])


if __name__ == "__main__":
    unittest.main()
