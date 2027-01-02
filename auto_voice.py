"""Auto voices: one voice for Hebrew, Arabic and English, each sentence read by the engine chosen
for its language (Settings of the "Auto" engine in the web UI, PUT /settings/auto, or a request's
options: {"auto": {"arabic": "harf"}}).

"auto/Tamer" is the recorded voice Tamer in every engine; "auto/female" and "auto/male" are
built-in voices of each engine, so different people. The server swaps an auto voice for the real
"<engine>/<voice>" of each part before anything is read (server.py, segments()), so the
library, the caches and the engines never meet it.
"""
import re

HEBREW, ARABIC, LATIN = re.compile("[א-ת]"), re.compile("[\u0620-\u064a\u0671-\u06d3]"), re.compile("[A-Za-z]")
SENTENCE = re.compile(r".+?(?:[.!?؟…]+[\"'»”)\]]*(?=\s)|(?=\s*\n)|\Z)\s*", re.DOTALL)
WORD = re.compile(r"\S+\s*")
SAME = "same"  # English goes on in the engine of the sentence before it, so the voice doesn't change

# First: the default. The Arabic ones are those tested with Arabic.
HEBREW_FIRST = ["bluev3", "lightblue"]
ARABIC_ENGINES = ["pokka", "harf", "qwenarabic", "chatterbox", "voxtream3"]
# What "female" and "male" are in engines that have no built-in voices of those names
BUILTIN = {"female": {"bluev3": "noa", "lightblue": "noa"}, "male": {"bluev3": "daniel", "lightblue": "daniel"}}


def split_languages(text: str) -> list[tuple[str | None, str, str | None]]:
    """-> [(language, part, joint)]: "he", "ar", "en" (nothing but Latin letters) or None (no letters),
    per sentence; a sentence with both Hebrew and Arabic is cut where the language changes, and its
    other words stay with the part before them. joint: what is between this part and the one
    before it: "inside" a sentence, "sentence", "line" or "paragraph". The parts add up to the text."""
    parts, joint = [], None
    lead = len(text) - len(text.lstrip())
    for m in SENTENCE.finditer(text, lead):
        sentence = m.group(0)
        cuts, now = [0], None
        for word in WORD.finditer(sentence):
            language = "he" if HEBREW.search(word.group(0)) else "ar" if ARABIC.search(word.group(0)) else None
            if language and now and language != now:
                cuts.append(word.start())
            now = language or now
        for start, end in zip(cuts, [*cuts[1:], len(sentence)]):
            part = sentence[start:end]
            language = ("he" if HEBREW.search(part) else "ar" if ARABIC.search(part)
                        else "en" if LATIN.search(part) else None)
            parts.append((language, part, "inside" if start else joint))
        breaks = sentence[len(sentence.rstrip()) :].count("\n")
        joint = "paragraph" if breaks > 1 else "line" if breaks else "sentence"
    if parts and lead:
        parts[0] = (parts[0][0], text[:lead] + parts[0][1], None)
    return parts


class AutoEngine:
    """Listed with the engines so its voices and settings are, but it never reads by itself."""

    name = "auto"
    label = "Auto"
    sample_rate = 44100
    custom_voices = False  # recordings are registered with the real engines
    uses_niqqud = True
    builtin_voices = set(BUILTIN)

    def __init__(self, engines: dict, saved: dict):
        """engines: the server's own dictionary, which can change. saved: {"hebrew": engine, ...}"""
        self.engines, self.saved = engines, dict(saved)

    def _able(self, first: list[str], flags: tuple, only: bool = False) -> list[str]:
        able = [e.name for e in self.engines.values()
                if e is not self and e.custom_voices and not any(getattr(e, flag, False) for flag in flags)]
        return [n for n in first if n in able] + ([] if only else [n for n in able if n not in first])

    def able(self) -> dict[str, list[str]]:
        """The engines that can be chosen for each language: they clone voices, and read it."""
        return {"hebrew": self._able(HEBREW_FIRST, ("no_hebrew", "arabic_first", "english_only")),
                "arabic": self._able(ARABIC_ENGINES, (), only=True),
                "english": [SAME, *self._able(HEBREW_FIRST, ("hebrew_only",))]}

    def available(self) -> bool:
        able = self.able()
        return bool(able["hebrew"] and able["arabic"])

    def chosen(self, options: dict | None = None) -> dict[str, str]:
        """{language: engine}: the request's choice, else the saved one, else the first that can."""
        options = options or {}
        return {language: next(n for n in (options.get(language), self.saved.get(language), *able) if n in able)
                for language, able in self.able().items()}

    def engines_used(self, options: dict | None = None) -> set[str]:
        return set(self.chosen(options).values()) - {SAME}

    @property
    def option_specs(self) -> list[dict]:
        chosen = self.chosen()
        return [{"key": language, "type": "select", "default": chosen[language], "choices": able,
                 "labels": {n: self.engines[n].label for n in able if n != SAME}}
                for language, able in self.able().items()]

    @property
    def reads_stress(self) -> bool:
        return getattr(self.engines[self.chosen()["hebrew"]], "reads_stress", False)

    @property
    def reads_latin_letters(self) -> bool:
        return getattr(self.engines[self.chosen()["hebrew"]], "reads_latin_letters", False)

    def _name_in(self, engine: str, voice: str) -> str:
        real = self.engines[engine]
        return voice if voice in real.voices else BUILTIN.get(voice, {}).get(engine, voice)

    def voice_in(self, engine: str, voice: str) -> str:
        return f"{engine}/{self._name_in(engine, voice)}"

    @property
    def voices(self) -> list[str]:
        """The voices every chosen engine has."""
        used = [self.engines[n] for n in self.engines_used()]
        recorded = [v for v in used[0].voices if v not in used[0].builtin_voices]
        return [v for v in [*BUILTIN, *recorded] if all(self._name_in(e.name, v) in e.voices for e in used)]

    def remove_voice(self, name: str) -> None:
        pass  # the real engines lose it, and it goes from the list with them

    def route(self, text: str, options: dict | None = None, last: str | None = None) -> tuple[list[tuple], str | None]:
        """-> ([(engine, part, joint)], last): neighbours of one engine together, joint as in split_languages.
        last: the language before this text ("hebrew" or "arabic"), for a text that goes on."""
        chosen, parts = self.chosen(options), []
        for language, part, joint in split_languages(text):
            if language in ("he", "ar"):
                last = "hebrew" if language == "he" else "arabic"
            engine = chosen[last or "hebrew"]
            if language == "en" and chosen["english"] != SAME:
                engine = chosen["english"]
            if parts and parts[-1][0] == engine:
                parts[-1][1] += part
            else:
                parts.append([engine, part, joint])
        return [(engine, part.strip(), joint) for engine, part, joint in parts], last

    def diacritize(self, text: str, **_) -> str:
        """The Hebrew parts with the niqqud their engine will read; the rest as typed."""
        engine = self.engines[self.chosen()["hebrew"]]
        if not engine.uses_niqqud:
            return text
        out = []
        for language, part, _joint in split_languages(text):
            body = part.strip()
            out.append(part.replace(body, engine.diacritize(body), 1) if language == "he" else part)
        return "".join(out)
