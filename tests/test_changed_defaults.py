"""KolAI for the API and BlueV3, Closer match for BlueV3; readings saved before keep what they were made with.

Run from the project folder: python -m unittest discover tests
"""
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    import torch

    import engines
except ImportError:  # an env without the app's packages
    engines = None

KOLAI, RENIKUD = {"phonemes": "kolai"}, {"phonemes": "renikud"}


@unittest.skipIf(engines is None, "needs the voice env")
class ChangedDefaultsTest(unittest.TestCase):
    def setUp(self):
        with mock.patch.object(torch.cuda, "is_available", lambda: True):
            self.bluev3 = engines.bluev3_options()
        self.qwen = engines.WORKER_OPTIONS["qwen"]
        self.omnivoice = engines.WORKER_OPTIONS["omnivoice"]  # has neither setting

    def used(self, specs, given):
        """What the engine reads with when a request gives these settings."""
        return engines.clean_options(specs, engines.with_defaults(specs, given))

    def test_a_request_that_chooses_nothing(self):
        bluev3 = self.used(self.bluev3, {})
        self.assertEqual((bluev3["phonemes"], bluev3["match"]), ("kolai", True))
        self.assertEqual(self.used(self.qwen, {})["phonemes"], "kolai")
        self.assertNotIn("phonemes", self.used(self.omnivoice, {}))

    def test_a_request_that_chooses(self):
        bluev3 = self.used(self.bluev3, {"phonemes": "renikud", "match": False})
        self.assertEqual((bluev3["phonemes"], bluev3["match"]), ("renikud", False))
        self.assertEqual(self.used(self.qwen, RENIKUD)["phonemes"], "renikud")

    def test_null_means_not_chosen(self):
        self.assertEqual(self.used(self.qwen, {"phonemes": None})["phonemes"], "kolai")

    def test_the_page_starts_on_kolai_in_bluev3_only(self):
        self.assertEqual({s["key"]: s["default"] for s in self.bluev3}["phonemes"], "kolai")
        self.assertEqual({s["key"]: s["default"] for s in self.qwen}["phonemes"], "renikud")

    def test_no_match_without_an_nvidia_gpu(self):
        with mock.patch.object(torch.cuda, "is_available", lambda: False):
            self.assertNotIn("match", self.used(engines.bluev3_options(), {}))

    def test_saved_with_what_was_used(self):
        specs = {"bluev3": self.bluev3}
        self.assertEqual(engines.options_to_save({}, specs), {"bluev3": {"phonemes": "kolai", "match": True}})
        self.assertEqual(engines.options_to_save({"bluev3": {"match": False, "steps": 6}}, specs),
                         {"bluev3": {"phonemes": "kolai", "steps": 6}})

    def test_older_readings_are_still_found(self):
        """Their settings, and so their cache keys, don't mention the two."""
        self.assertEqual(engines.options_to_save({"qwen": RENIKUD}, {"qwen": self.qwen}), {})
        self.assertEqual(engines.options_to_save({"bluev3": {**RENIKUD, "match": False}}, {"bluev3": self.bluev3}), {})
        self.assertEqual(engines.options_to_save({}, {"omnivoice": self.omnivoice}), {})

    def test_the_same_reading_is_saved_the_same_way(self):
        specs = {"bluev3": self.bluev3}
        self.assertEqual(engines.options_to_save({"bluev3": {"match": True, **KOLAI}}, specs), engines.options_to_save({}, specs))

    def test_editing_an_older_reading_keeps_its_sound(self):
        for saved, phonemes, match in (({}, "renikud", False), ({"bluev3": KOLAI}, "kolai", False),
                                       (engines.options_to_save({}, {"bluev3": self.bluev3}), "kolai", True)):
            given = engines.saved_options(saved, {"bluev3": self.bluev3})
            used = self.used(self.bluev3, given["bluev3"])
            self.assertEqual((used["phonemes"], used["match"]), (phonemes, match), saved)

    def test_other_settings_pass_through(self):
        self.assertEqual(engines.options_to_save({"qwen": {"seed": 7}}, {"omnivoice": self.omnivoice}), {"qwen": {"seed": 7}})
        self.assertEqual(engines.saved_options({"qwen": {"seed": 7}}, {"omnivoice": self.omnivoice}), {"qwen": {"seed": 7}})


if __name__ == "__main__":
    unittest.main()
