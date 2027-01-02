"""Podcasts: lines each read by their own speaker's voice, and the saved podcasts.

Run from the project folder: python -m unittest discover tests
"""
import sys
import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import backup  # noqa: E402
import podcast  # noqa: E402
from podcast import Line, Podcast  # noqa: E402

TWO = [{"name": "תאמר", "voice": "bluev3/Tamer"}, {"name": "Noa", "voice": "lightblue/noa"}]


def lines(*pairs):
    return [Line(speaker=s, voice=v, text=t) for s, v, t in pairs]


class LinesTest(unittest.TestCase):
    def test_each_line_is_read_by_its_voice_in_order(self):
        self.assertEqual(podcast.segments(lines(("A", "x/a", "שלום"), ("B", "x/b", "hi"), ("A", "x/a", "ok"))),
                         [("speech", "x/a", "שלום"), ("speech", "x/b", "hi"), ("speech", "x/a", "ok")])

    def test_two_lines_of_one_speaker_stay_two(self):
        self.assertEqual(len(podcast.segments(lines(("A", "x/a", "one"), ("A", "x/a", "two")))), 2)

    def test_a_name_with_a_colon_in_the_text_is_just_text(self):
        self.assertEqual(podcast.segments(lines(("A", "x/a", "Noa: hello"))), [("speech", "x/a", "Noa: hello")])

    def test_pauses_work_inside_a_line(self):
        self.assertEqual(podcast.segments(lines(("A", "x/a", "one [pause 2] two"))),
                         [("speech", "x/a", "one"), ("pause", 2.0), ("speech", "x/a", "two")])

    def test_the_text_kept_in_the_library_names_the_speakers(self):
        self.assertEqual(podcast.as_text(lines(("תאמר", "x/a", "שלום"), ("", "x/b", "hi"))), "תאמר: שלום\nhi")

    def test_an_empty_line_is_refused(self):
        with self.assertRaises(ValidationError):
            Line(voice="x/a", text="")


class SavedTest(unittest.TestCase):
    def test_one_to_five_speakers(self):
        for count in (0, 6):
            with self.assertRaises(ValidationError):
                Podcast(name="p", speakers=TWO[:1] * count)
        self.assertEqual(len(Podcast(name="p", speakers=TWO[:1] * 5).speakers), 5)

    def test_a_line_belongs_to_a_speaker_of_the_podcast(self):
        with self.assertRaises(ValidationError):
            Podcast(name="p", speakers=TWO, lines=[{"speaker": 2, "text": "x"}])

    def test_an_unfinished_line_can_be_saved(self):
        self.assertEqual(Podcast(name="p", speakers=TWO, lines=[{"speaker": 1, "text": ""}]).lines[0].text, "")

    def test_save_load_and_delete(self):
        with tempfile.TemporaryDirectory() as folder:
            store = podcast.Store(Path(folder) / "podcasts.json")
            self.assertEqual(store.load(), {})
            store.save(Podcast(name=" פרק 1 ", speakers=TWO, lines=[{"speaker": 1, "text": "שלום"}]))
            store.save(Podcast(name="two", speakers=TWO))
            self.assertEqual(list(store.load()), ["פרק 1", "two"])
            self.assertEqual(store.load()["פרק 1"], {"speakers": TWO, "lines": [{"speaker": 1, "text": "שלום"}]})
            self.assertEqual(list(store.delete("two")), ["פרק 1"])
            self.assertEqual(list(store.delete("gone")), ["פרק 1"])

    def test_a_backup_is_added_to_what_is_there(self):
        with tempfile.TemporaryDirectory() as folder:
            store = podcast.Store(Path(folder) / "podcasts.json")
            store.save(Podcast(name="mine", speakers=TWO))
            store.merge({"theirs": {"speakers": TWO, "lines": []}, "broken": {"speakers": []}, "worse": 5})
            self.assertEqual(list(store.load()), ["mine", "theirs"])

    def test_backups_include_them(self):
        self.assertIn("podcasts.json", backup.JSON_FILES)


if __name__ == "__main__":
    unittest.main()
