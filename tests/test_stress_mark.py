"""The stress mark (U+05AB, "ole") and Latin names inside Hebrew: which engines get them, and how.

Run from the project folder: python -m unittest discover tests
"""
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    import numpy as np

    import engines
    import hebrew_phonemes
    import text_prep
except ImportError:  # an env without the app's packages
    engines = None

STRESS = "\u05ab"
BARBER = "הסַפָּ" + STRESS + "ר הזה"
RENIKUD = Path(__file__).resolve().parent.parent / "models" / "renikud-plus" / "model.onnx"


@unittest.skipIf(engines is None, "needs the voice env")
class PreparedTextTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dictionary = text_prep.Dictionary(Path(folder.name) / "words.json")

    def said(self, text, engine, normalize=True):
        return text_prep.prepare_for(engine, text, self.dictionary, normalize)

    def test_only_engines_that_read_the_stress_mark_get_it(self):
        other = types.SimpleNamespace()
        for normalize in (True, False):
            for cls in (engines.BlueV3Engine, engines.LightBlueEngine, engines.BlueTTS25Engine, engines.KokoroEngine):
                self.assertEqual(self.said(BARBER, cls, normalize), BARBER)
            self.assertEqual(self.said(BARBER, other, normalize), BARBER.replace(STRESS, ""))

    def test_bluev3_gets_latin_letters_as_written(self):
        """Whisper heard its CNN, FBI and IBM right in 12 of 12 readings so, and in 4 of 12 as Hebrew letter names."""
        self.assertEqual(self.said("ערוץ ה-CNN ו-NASA", engines.BlueV3Engine), "ערוץ ה-CNN ונאסא")
        self.assertEqual(self.said("ערוץ ה-CNN", engines.LightBlueEngine), "ערוץ הסי-אן-אן")

    def test_numbers_are_still_words(self):
        self.assertEqual(self.said("יש לי 5 ילדים.", engines.BlueV3Engine), "יש לי חמישה ילדים.")


class FakeFront:
    _renikud = "the first one"


@unittest.skipIf(engines is None, "needs the voice env")
class BlueV3Test(unittest.TestCase):
    def setUp(self):
        self.engine = e = engines.BlueV3Engine.__new__(engines.BlueV3Engine)  # without loading the model
        e.lock, e.sample_rate, e.voices, e.recordings = threading.Lock(), 44100, {"noa": "noa"}, {}
        e._limit_peak = lambda audio: audio
        front = self.front = FakeFront()
        g2p = types.SimpleNamespace(renikud=None, site_front=lambda: front)
        self.read = []

        class TTS:
            def __call__(_, text, **settings):
                self.read.append((text, g2p.renikud, front._renikud))
                return np.ones((1, 44100), np.float32), None

        e.tts = TTS()
        e.tts.g2p = g2p
        patch = mock.patch.object(engines.hebrew_phonemes, "load", lambda name, **_: name)
        patch.start()
        self.addCleanup(patch.stop)

    def test_every_reading_uses_the_chosen_pronunciation(self):
        """The package keeps the first model it was given: without this, KolAI was ignored."""
        for phonemes in ("renikud", "kolai", "renikud"):
            self.engine.synthesize("שלום", "noa", 1.0, phonemes=phonemes)
            self.assertEqual(self.read[-1], ("שלום", phonemes, phonemes))

    def test_no_dash_before_a_latin_word(self):
        """The dash was read as a break: "ב- what's up"."""
        for text, expected in (("הודעה ב-WhatsApp אתמול", "הודעה ב WhatsApp אתמול"), ("ושב־IBM יודעים", "ושב IBM יודעים"),
                               ("תל-Aviv, בית-ספר", "תל-Aviv, בית-ספר")):
            self.engine.synthesize(text, "noa", 1.0)
            self.assertEqual(self.read[-1][0], expected)

    def test_other_languages_keep_theirs(self):
        self.engine.synthesize("e-mail", "noa", 1.0, language="en")
        self.assertEqual(self.read[-1][0], "e-mail")


@unittest.skipIf(engines is None or not RENIKUD.exists(), "needs the voice env and RenikudPlus")
class RealModelTest(unittest.TestCase):
    def test_the_mark_sets_the_stress(self):
        g2p = hebrew_phonemes.load("renikud", niqqud="use")
        self.assertEqual(g2p.phonemize(BARBER), "hasapˈaʁ hazˈe")
        self.assertEqual(g2p.phonemize(BARBER.replace(STRESS, "")), "hasˈapaʁ hazˈe")
        self.assertNotIn(STRESS, g2p.vocalize(BARBER))


if __name__ == "__main__":
    unittest.main()
