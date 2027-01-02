"""Podcasts: a list of lines, each read by the voice of its speaker, and the saved podcasts.

Unlike dialogue mode (script.py) the speaker isn't part of the text, so a colon in a line is
only a colon, and two lines of one speaker stay two.
"""
import json
import threading
from pathlib import Path

from pydantic import BaseModel, Field, model_validator

from script import _split_pauses

MAX_SPEAKERS = 5
MAX_LINES = 500
MAX_CHARS = 20000  # in one podcast: about 25 minutes


class Line(BaseModel):
    """One line of a reading request."""
    voice: str
    text: str = Field(..., min_length=1, max_length=5000)
    speaker: str = Field("", max_length=40)  # a name, for the library's text only


def segments(lines: list[Line]) -> list[tuple]:
    """-> [("speech", voice_id, text) | ("pause", seconds)], as script.parse gives for a text."""
    return [seg for line in lines for seg in _split_pauses(line.text, line.voice)]


def as_text(lines: list[Line]) -> str:
    return "\n".join(f"{line.speaker}: {line.text}" if line.speaker else line.text for line in lines)


class Speaker(BaseModel):
    name: str = Field("", max_length=40)
    voice: str = Field(..., max_length=200)


class SavedLine(BaseModel):
    speaker: int = Field(0, ge=0)  # which of the podcast's speakers
    text: str = Field("", max_length=5000)


class Podcast(BaseModel):
    name: str = Field(..., min_length=1, max_length=60)
    speakers: list[Speaker] = Field(..., min_length=1, max_length=MAX_SPEAKERS)
    lines: list[SavedLine] = Field([], max_length=MAX_LINES)

    @model_validator(mode="after")
    def check(self):
        self.name = self.name.strip()
        if not self.name:
            raise ValueError("The podcast needs a name.")
        if any(line.speaker >= len(self.speakers) for line in self.lines):
            raise ValueError("A line has a speaker that isn't in the podcast.")
        return self


class Store:
    """The saved podcasts: {name: {"speakers", "lines"}} in one JSON file."""

    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()

    def load(self) -> dict:
        return json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}

    def _write(self, podcasts: dict) -> dict:
        fresh = self.path.with_suffix(".tmp")
        fresh.write_text(json.dumps(podcasts, ensure_ascii=False, indent=2), encoding="utf-8")
        fresh.replace(self.path)
        return podcasts

    def save(self, podcast: Podcast) -> dict:
        with self.lock:
            return self._write({**self.load(), podcast.name: podcast.model_dump(exclude={"name"})})

    def merge(self, others: dict) -> None:
        """Adds the podcasts of a backup, in place of those with the same name; a broken one is left out."""
        good = {}
        for name, content in others.items():
            try:
                podcast = Podcast(name=name, **content)
                good[podcast.name] = podcast.model_dump(exclude={"name"})
            except (TypeError, ValueError):  # ValidationError is a ValueError
                continue
        if good:
            with self.lock:
                self._write({**self.load(), **good})

    def delete(self, name: str) -> dict:
        with self.lock:
            podcasts = self.load()
            podcasts.pop(name, None)
            return self._write(podcasts)
