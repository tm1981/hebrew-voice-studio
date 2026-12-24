"""The pronunciation setting: RenikudPlus unless KolAI is asked for, and one shared copy of each.

Run from the project folder: python -m unittest discover tests
"""
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import hebrew_phonemes
import model_files

try:
    import engines
except ImportError:  # an env without the app's packages
    engines = None


class FakeG2P:
    def __init__(self, path, **settings):
        self.path, self.settings = Path(path), settings

    def vocalize(self, text):
        return f"{self.path.parent.name}:{text}"


class HebrewPhonemesTest(unittest.TestCase):
    def setUp(self):
        for patch in (mock.patch.dict(sys.modules, renikud_onnx=types.SimpleNamespace(G2P=FakeG2P)),
                      mock.patch.object(hebrew_phonemes, "ensure", lambda source, marker: Path("models") / marker),
                      mock.patch.dict(hebrew_phonemes._loaded, clear=True)):
            patch.start()
            self.addCleanup(patch.stop)

    def test_every_choice_can_be_downloaded(self):
        for source, marker in hebrew_phonemes.FILES.values():
            _, repo, files, folder = model_files.SOURCES[source]
            self.assertRegex(repo, r"@[0-9a-f]{40}$")
            self.assertIn(marker, [f"{folder}/{name}" for name in files])

    def test_one_copy_per_model_and_settings(self):
        kolai = hebrew_phonemes.load("kolai", niqqud="use")
        self.assertIs(hebrew_phonemes.load("kolai", niqqud="use"), kolai)
        self.assertIsNot(hebrew_phonemes.load("kolai"), kolai)
        self.assertIsNot(hebrew_phonemes.load("renikud", niqqud="use"), kolai)

    @unittest.skipIf(engines is None, "needs the voice env")
    def test_renikud_unless_kolai_is_chosen(self):
        specs = [engines.PHONEMES]
        for given, expected in (({}, "renikud"), ({"phonemes": "kolai"}, "kolai"), ({"phonemes": "other"}, "renikud")):
            self.assertEqual(engines.clean_options(specs, given), {"phonemes": expected})

    @unittest.skipIf(engines is None, "needs the voice env")
    def test_niqqud_preview_follows_the_choice(self):
        for cls in (engines.LightBlueEngine, engines.BlueTTS25Engine, engines.PiperNoaEngine):
            engine = cls.__new__(cls)  # without loading its voice model
            self.assertEqual(engine.diacritize("שלום"), "renikud-plus:שלום")
            self.assertEqual(engine.diacritize("שלום", phonemes="kolai"), "kolai-nikud:שלום")


if __name__ == "__main__":
    unittest.main()
