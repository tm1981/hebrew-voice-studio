"""Text preparation applied before every engine: the user's pronunciation dictionary,
then Hebrew normalization (abbreviations, currency, dates, numbers). Numbers in English
and Arabic sentences become English and Arabic words instead.

Engines handle digits and abbreviations inconsistently ("15:30", "ד"ר", "250 ₪"), so
everything is turned into plain Hebrew words first. Numbers use hebrew-num2words (it
already agrees numbers with the noun's gender: "3 ילדים" -> "שלושה ילדים"); dates and
currency are rewritten here because it leaves them broken.

The dictionary lives in pronunciations.json: {"word": "how to read it"}. The replacement
can carry niqqud or be a phonetic spelling. Entries of 3+ letters also match behind the
Hebrew prefixes ו ה ב ל מ ש כ ("ותאמר" matches "תאמר"); shorter ones match the exact word.
"""
import json
import re
import threading
from pathlib import Path

import hebrew_num2words as num2words
from num2words import num2words as num2words_en

from paths import DATA_DIR

DICTIONARY_FILE = DATA_DIR / "pronunciations.json"

HEBREW = "א-ת"
MARKS = "֑-ׇ"
LETTER = rf"[{HEBREW}{MARKS}A-Za-z0-9]"
PREFIXES = "והבלמשכ"
MIN_PREFIXED_LETTERS = 3

# Common abbreviations; a dictionary entry with the same key overrides these.
ABBREVIATIONS = {
    'ד"ר': "דוקטור",
    'עו"ד': "עורך דין",
    'רו"ח': "רואה חשבון",
    "פרופ'": "פרופסור",
    "גב'": "גברת",
    'ש"ח': "שקלים",
    'וכו\'': "וכולי",
    "מס'": "מספר",
    "רח'": "רחוב",
    'ת"א': "תל אביב",
    'בע"מ': "בעירבון מוגבל",
    'אח"כ': "אחר כך",
    'בי"ס': "בית ספר",
    'ביה"ס': "בית הספר",
    'צה"ל': "צהל",
    'ארה"ב': "ארצות הברית",
    'יו"ר': "יושב ראש",
    'מנכ"ל': "מנכל",
    'סמנכ"ל': "סמנכל",
    'כנ"ל': "כנזכר לעיל",
    'ז"ל': "זכרונו לברכה",
    'בס"ד': "בסיעתא דשמיא",
    'ע"י': "על ידי",
    'ע"פ': "על פי",
    'לפנה"ס': "לפני הספירה",
    'לספה"נ': "לספירת הנוצרים",
}

CURRENCY = {"₪": "שקלים", "$": "דולר", "€": "יורו", "£": "פאונד"}
# A Hebrew price is read here, not by hebrew-num2words: after "כרטיס" or "מספר" it reads the
# number digit by digit, and "49.90" came out "ארבעים ותשע תשעים". (one, many, cent one, cents)
HEBREW_MONEY = {
    "₪": ("שקל", "שקלים", "אגורה", "אגורות"),
    "$": ("דולר", "דולר", "סנט", "סנט"),
    "€": ("יורו", "יורו", "סנט", "סנט"),
    "£": ("פאונד", "פאונד", "פני", "פני"),
}
HEBREW_CURRENCY_WORDS = {"שקל": "₪", "שקלים": "₪", "דולר": "$", "דולרים": "$", "יורו": "€", "פאונד": "£"}
FEMININE_CENTS = {"אגורה"}
# Numbers in English ("I am 10 years old") are read in English. The next word in the same
# sentence decides ("יש לי 3 apples" -> "three apples"), or the one before when the number
# ends the sentence ("born in 1990."). So does a sentence with English and no Hebrew or Arabic
# ("No. 5", "16GB"), and for one with no letters ("2.") its line, then the whole text; a number
# with no letters anywhere stays Hebrew.
ENGLISH_CURRENCY = {"$": ("dollar", "cent"), "€": ("euro", "cent"), "£": ("pound", "penny"), "₪": ("shekel", "agora")}
ENGLISH_PLURAL = {"penny": "pence", "agora": "agorot"}
YEAR_BEFORE = {"in", "since", "from", "until", "till", "by", "of", "year", "circa", "early", "late", "mid"}
# Day/month without a year ("on 3/4") is a date only after one of these; otherwise a fraction.
DATE_BEFORE = {"on", "by", "until", "till", "from", "since", "before", "after", "dated"}
MONTHS = ("January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December")
# Same formats as _DATE (day first, "/" or ".", 2- or 4-digit year), plus "d/m" with no year.
_ENGLISH_DATE = re.compile(r"(?<![\w.,/:])(\d{1,2})([/.])(\d{1,2})(?:[/.](\d{4}|\d{2}))?(?![\w/]|[.,:]\d)")
_ENGLISH_NUMBER = re.compile(
    r"(?<![\w.,/:])(?:([$€£₪])\s*)?(\d{1,3}(?:,\d{3})+(?!\d)|\d+)(?:\.(\d+))?"
    r"(?::(\d{2}))?(?:(st|nd|rd|th)\b|\s*(%)|\s*([$€£₪]))?(?![\w/]|[.,:]\d)"
)
_WORD_BEFORE = re.compile(rf"([{HEBREW}A-Za-z][{HEBREW}{MARKS}A-Za-z'’]*)[^{HEBREW}{MARKS}A-Za-z.!?\n]*$")
_WORD_AFTER = re.compile(rf"^[^{HEBREW}A-Za-z.!?\n]*([{HEBREW}A-Za-z])")
_LATIN = re.compile(r"[A-Za-z]")
ARABIC = "ء-ي"
ARABIC_DUALS = {"مئتا", "ألفا", "مليونا", "مليارا"}
_ARABIC_WORD_NEXT = re.compile(r"[ \t]*[ء-ي]")
ARABIC_CURRENCY = {"₪": "شيكل", "$": "دولار", "€": "يورو", "£": "جنيه"}
ARABIC_MONTHS = ("يناير", "فبراير", "مارس", "أبريل", "مايو", "يونيو", "يوليو",
                 "أغسطس", "سبتمبر", "أكتوبر", "نوفمبر", "ديسمبر")
_LETTERS = f"{HEBREW}A-Za-z{ARABIC}"
_LETTER_AFTER = re.compile(rf"^[^{_LETTERS}.!?؟\n]*([{_LETTERS}])")
_LETTER_BEFORE = re.compile(rf"([{_LETTERS}])[^{_LETTERS}.!?؟\n]*$")
_ARABIC_LETTER = re.compile(rf"[{ARABIC}]")
_ANY_LETTER = re.compile(rf"[{_LETTERS}]")
_NOT_ENGLISH_LETTER = re.compile(rf"[{HEBREW}{ARABIC}]")
_SENTENCE_END = re.compile(r"[.!?؟]\s")
# Digits and Latin letters in one word: "16GB", "3.5GHz", "M4", "1990s"
_GLUED_NUMBER = re.compile(r"(?<!\w)(?:\d+(?:\.\d+)?[A-Za-z]|[A-Za-z]+\d)[A-Za-z\d]*(?!\w)")
_GLUED_PARTS = re.compile(r"\d+(?:\.\d+)?|[A-Za-z]+")
_ORDINAL = re.compile(r"\d+(?:st|nd|rd|th)")
_LIST_ITEM = re.compile(r"^[ \t]*(\d{1,3})\.[ \t]+(\S(?:.*\S)?)[ \t]*$", re.M)
_DECADE = re.compile(r"(\d{1,3}0)s")
ROUND_PLURAL = {"100": "hundreds", "1000": "thousands"}  # "1000s of people", not "one thousands"
# "24/7", "50/50", "3/4", "1 1/2", once _ENGLISH_DATE has taken the dates
CLOCK = {"am": "A M", "pm": "P M"}  # read as letters: "ten am" came out as "tenement"
_ENGLISH_PAIR = re.compile(r"(?<![\w.,/:])(?:(\d{1,2}) )?(\d+)/(\d+)(?![\w/]|[.,:]\d)")
FRACTION_NAMES = {2: "half", 4: "quarter"}
# Tenths are left out: "8/10" is usually a score, not a fraction.
FRACTION_DENOMINATORS = {2, 3, 4, 5, 6, 7, 8, 9, 12, 16}
# "2024-03-12", rewritten as "12/03/2024" so the date rule of each language reads it
_ISO_DATE = re.compile(r"(?<![\w.,/:])(?<!\d-)(\d{4})-(\d{2})-(\d{2})(?![\w/-]|[.,:]\d)")
# Phone numbers, read digit by digit with a pause between groups: "054-123-4567", "03-6123456",
# "0541234567", "555-123-4567", "(555) 123-4567", "+972 54 123 4567". Not "10-20" or "1990-2000".
_PHONE = re.compile(
    rf"(?<![{HEBREW}\w.,/:+-])(?:([{PREFIXES}]{{1,3}})-)?"
    r"(\+\d{1,3}(?:[ -]\(?\d{1,4}\)?){1,4}[ -]\d{3,7}|\(\d{2,4}\) ?\d{3,4}-\d{4}|0\d{1,3}-\d{3,7}(?:-\d{3,4})?"
    r"|\d{3}-\d{3}-\d{4}|0\d{8,9}|\+\d{8,13})"
    r"(?![\w/-]|[.,:]\d)"
)
DIGITS = {
    "en": ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"),
    "ar": ("صفر", "واحد", "اثنان", "ثلاثة", "أربعة", "خمسة", "ستة", "سبعة", "ثمانية", "تسعة"),
    "he": tuple(num2words.FEM_UNITS[:10]),
}
PLUS = {"en": "plus", "ar": "زائد", "he": "פלוס"}
# "1990-2000", "1990–95": a range of years when the second is later, read with "to" between
_YEAR_RANGE = re.compile(
    rf"(?<![{HEBREW}\w.,/:+-])(?:([{PREFIXES}]{{1,3}})-)?(1\d{{3}}|20\d{{2}})\s*[-–]\s*(\d{{4}}|\d{{2}})(?![\w/-]|[.,:]\d)"
)
# Hebrew uses "עד" even after "בין": with "ל" Whisper lost a digit of "1939" in 3 of 6 readings.
RANGE_WORD = {"en": "to", "ar": "إلى", "he": "עד"}
_NUMBER = r"\d+(?:[.,]\d+)*"
_MONEY_AMOUNT = r"(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d{1,2}))?"
# "250 ₪", "₪250", "49.90 שקלים", with an attached prefix: "ב-250 ₪" -> "במאתיים וחמישים שקלים"
_HEBREW_MONEY = re.compile(
    rf"(?<![{HEBREW}\w.,/:])(?:([{PREFIXES}]{{1,3}})-)?"
    rf"(?:([₪$€£])\s*{_MONEY_AMOUNT}(?![\d\w]|[.,]\d)"
    rf"|{_MONEY_AMOUNT}(?:\s*([₪$€£])|\s+(שקלים|שקל|דולרים|דולר|יורו|פאונד)(?![{HEBREW}])))"
)
_SCALE_CURRENCY = re.compile(r"(מיליון|מיליארד|אלף)\s*([₪$€£])")  # "1.5 מיליון ₪"
_CURRENCY_AFTER = re.compile(rf"({_NUMBER})\s*([₪$€£])")
_CURRENCY_BEFORE = re.compile(rf"([₪$€£])\s*({_NUMBER})")
# An attached prefix ("ב-12/03") joins the expanded words without its hyphen ("בשנים עשר").
_DATE = re.compile(rf"(?:([{PREFIXES}]{{1,3}})-?)?(?<!\d)(\d{{1,2}})[/.](\d{{1,2}})[/.](\d{{4}}|\d{{2}})(?!\d)")
_ARABIC_DATE = re.compile(r"(?<![\d/.])(\d{1,2})[/.](\d{1,2})[/.](\d{4}|\d{2})(?!\d)")
_ARABIC_NUMBER = re.compile(rf"(?:([₪$€£])\s?)?(?<![\w.,/:])({_NUMBER})(?::(\d{{2}})(?!\d))?(?:\s?([%٪]))?(?:\s?([₪$€£]))?")
# "1/2", "9/10", "24/7", or a day and month: which one is in _expand_arabic_pair
_ARABIC_PAIR = re.compile(r"(?<![\w.,/:])(\d{1,4})([/.])(\d{1,4})(?![\w/]|[.,:]\d)")
ARABIC_DATE_BEFORE = {"يوم", "ليوم", "بيوم", "تاريخ", "بتاريخ", "لتاريخ"}
# With "/" these say a date too; with "." they can come before a plain number ("من 3.5 كيلو")
ARABIC_SLASH_DATE_BEFORE = {"في", "من", "لحد", "لغاية", "حتى", "قبل", "بعد", "منذ"}
ARABIC_FRACTIONS = {(1, 2): "نصف", (1, 3): "ثلث", (2, 3): "ثلثين", (1, 4): "ربع", (3, 4): "ثلاثة أرباع"}
# Letters written onto a number ("ب250", "و5", "وال20", "بـ250"). JOINT keeps them apart from it until it
# is in words: the number rules leave a number inside a word alone, and then Hebrew's took it.
JOINT = "\u2060"
_ARABIC_PREFIX = re.compile(r"(?<!\w)([وف]?[بلك]?(?:ال)?|[وف]?لل)ـ?(?=\d)")
_LAST_ARABIC_WORD = re.compile(rf"([{ARABIC}]+)[ \t]*$")
_NEXT_SCRIPT = re.compile(rf"^[^{HEBREW}{ARABIC}.!?؟\n]*([{HEBREW}{ARABIC}])")
_SENTENCE_BREAK = re.compile(r"[.!?؟]\s+|\n")
_LAST_LETTER = re.compile(rf"([{_LETTERS}])[^{_LETTERS}]*$")
_LAST_SCRIPT = re.compile(rf"([{HEBREW}{ARABIC}])[^{HEBREW}{ARABIC}.!?؟\n]*$")
_GERSHAYIM = str.maketrans({"״": '"', "׳": "'", "“": '"', "”": '"', "’": "'"})


def _entry_pattern(word: str) -> re.Pattern:
    """Regex for a dictionary word: quote marks match both ASCII and Hebrew gershayim,
    and Hebrew prefixes are allowed for words long enough not to collide."""
    body = re.escape(word.translate(_GERSHAYIM)).replace('"', '["״]').replace("'", "['׳]")
    letters = len(re.findall(rf"[{HEBREW}]", word))
    prefix = f"(?:[{PREFIXES}]{{1,3}}-?)?" if letters >= MIN_PREFIXED_LETTERS else ""
    return re.compile(rf"(?<!{LETTER})({prefix}){body}(?!{LETTER})")


class Dictionary:
    """The user's pronunciation dictionary, saved to pronunciations.json."""

    def __init__(self, path: Path = DICTIONARY_FILE):
        self.path = path
        self.lock = threading.Lock()
        self.entries: dict[str, str] = {}
        if path.exists():
            self.entries = json.loads(path.read_text(encoding="utf-8"))
        self._compile()

    def _compile(self):
        # Longest first, so "בית הספר" wins over "בית".
        self.patterns = [(_entry_pattern(w), r) for w, r in sorted(self.entries.items(), key=lambda e: -len(e[0]))]

    def _save(self):
        self.path.write_text(json.dumps(self.entries, ensure_ascii=False, indent=2), encoding="utf-8")
        self._compile()

    def set(self, word: str, reading: str):
        with self.lock:
            self.entries[word] = reading
            self._save()

    def merge(self, entries: dict[str, str]):
        """Adds these words (a restored backup); a word already here takes the new reading."""
        with self.lock:
            self.entries.update(entries)
            self._save()

    def remove(self, word: str):
        with self.lock:
            self.entries.pop(word, None)
            self._save()

    def apply(self, text: str) -> str:
        for pattern, reading in self.patterns:
            text = pattern.sub(lambda m, r=reading: m.group(1) + r, text)
        return text


_ABBREVIATION_PATTERNS = [(_entry_pattern(w), r) for w, r in sorted(ABBREVIATIONS.items(), key=lambda e: -len(e[0]))]


# --- Two corrections to the number library (hebrew_num2words), made here so the library stays as it is.
#
# It reads a bare 0-24 after ב/מ/ל as an hour on a 12-hour clock ("ב-8 נפגשנו"), unless the next
# word is a counted noun, and it only knows plain plurals (...ים, ...ות). "ב-22 מרכזי בקרת טיסה"
# became "בעשר מרכזי בקרת טיסה": twenty-two read as ten, by every engine. So:
#   - from 13 up, where the hour reading changes the number, it is kept only where the text says it
#     is a time ("בשעה 22"); anywhere else the number is read as it is written;
#   - a construct plural after the number ("22 מרכזי...", "5 חברי...") counts as its noun, masculine.
_HOUR_WORDS = {"שעה", "השעה", "בשעה", "לשעה", "משעה", "מהשעה", "שעות", "השעות", "בשעות", "שעון", "השעון"}
# Words ending in י that are not a plural noun in construct state
_NOT_CONSTRUCT = {"אני", "אחרי", "לפני", "כדי", "בלי", "אולי", "מתי", "שלי", "עלי", "אלי", "אצלי", "בשבילי", "איתי",
                  "שני", "שלישי", "רביעי", "חמישי", "שישי", "שביעי", "שמיני", "תשיעי", "עשירי", "ראשי", "כללי",
                  "מדי", "לגבי", "כלפי", "בידי", "לפי", "אפילו", "ואני", "כי", "מי", "די", "חצי", "שתי", "אחי", "אתי", "לי", "בי",
                  "אחרי", "שלפני", "שאחרי", "ולפני", "ואחרי", "אזי", "כלי", "פרי", "שבי", "רבי",
                  "קיי", "איי", "וואי"}  # letter names: "4K" is "ארבע קיי"
_WORD_EDGES = ".,:;!?\"'()[]-–—"
_library_integer = num2words.expand_integer


def _construct_plural_next(next_words: list[str]) -> bool:
    word = next_words[0].strip(_WORD_EDGES) if next_words else ""
    if len(word) >= 4 and word.endswith("תי"):
        return False  # "ונסעתי", "קניתי": a verb, not a noun
    return len(word) >= 3 and word.endswith("י") and word not in _NOT_CONSTRUCT and not re.search(r"[^א-ת]", word)


def _expand_integer(body: str, pre: str, prev_words: list[str], next_words: list[str]) -> str:
    words = _library_integer(body, pre, prev_words, next_words)
    if not body.isdigit():
        return words
    n = int(body)
    as_hour = 0 <= n <= 24 and words == num2words._hour_word(n)
    as_bare = words == num2words.cardinal(n, num2words.MASC if n == 1 else num2words.FEM)
    if not (as_hour or as_bare):
        return words  # a year, an ordinal, a code, or a number with a noun the library knew
    if {w.strip(_WORD_EDGES) for w in prev_words[-3:]} & _HOUR_WORDS:
        # the text says it is a time: both ends of "בין השעות 14 ל-16" the same way
        return num2words._hour_word(n) if 0 <= n <= 24 else words
    if _construct_plural_next(next_words):
        return num2words.cardinal(n, num2words.MASC, construct=n == 2)
    if as_hour and n >= 13:
        return num2words.cardinal(n, num2words.FEM)
    return words


num2words.expand_integer = _expand_integer
# "ב־22": the Hebrew hyphen (maqaf) between a prefix and a number, as the plain one the rules know
_MAQAF_NUMBER = re.compile(rf"(?<![{HEBREW}])([{PREFIXES}]{{1,3}})־(?=\d)")


# --- Latin abbreviations inside Hebrew ("ב-CNN דווח", "סוכני ה-FBI"): engines read them as a word
# ("קנן", "פבי") or drop them. Written as the letters' Hebrew names, joined with hyphens, both Qwen
# and Chatterbox said them right; with spaces between the names Chatterbox still stumbled.
LETTER_NAMES = {"A": "איי", "B": "בי", "C": "סי", "D": "די", "E": "אי", "F": "אף", "G": "ג'י", "H": "אייץ'", "I": "איי",
                "J": "ג'יי", "K": "קיי", "L": "אל", "M": "אם", "N": "אן", "O": "או", "P": "פי", "Q": "קיו", "R": "אר",
                "S": "אס", "T": "טי", "U": "יו", "V": "וי", "W": "דאבליו", "X": "אקס", "Y": "וואי", "Z": "זי"}
# Said as words, not letter by letter
ACRONYM_WORDS = {"NASA": "נאסא", "NATO": "נאטו", "UNESCO": "אונסקו", "OPEC": "אופק", "FIFA": "פיפא", "IKEA": "איקאה",
                 "COVID": "קוביד", "LED": "לד", "SIM": "סים", "PIN": "פין", "WAZE": "וייז", "ZOOM": "זום"}
_ROMAN = re.compile(r"^[IVX]+$")
# Short words people write in capitals; not abbreviations
_SHOUTED = {"WOW", "YES", "NO", "HI", "GO", "TOP", "NEW", "THE", "AND", "FOR", "SALE", "FREE", "STOP", "HOT", "BIG"}
_ACRONYM = re.compile(rf"(?<![A-Za-z0-9.'’-])(?:([{PREFIXES}]{{1,3}})[-־])?((?:[A-Z]\.){{1,5}}[A-Z]?|[A-Z]{{2,6}})(?![A-Za-z0-9'’])")
_LATIN_WORD_BEFORE = re.compile(r"([A-Za-z][A-Za-z'’.]*)[^A-Za-zא-ת.!?\n]*$")
_LATIN_WORD_AFTER = re.compile(r"^[^A-Za-zא-ת.!?\n]*([A-Za-z][A-Za-z'’]*)")
_HEBREW_NEAR = re.compile(rf"[{HEBREW}]")


def _expand_acronym(m: re.Match, spell: bool = True) -> str:
    prefix, letters = m.group(1) or "", m.group(2).replace(".", "")
    text = m.string
    if len(letters) < 2 or letters in _SHOUTED or _ROMAN.match(letters):
        return m.group(0)  # one letter, a word in capitals, or a Roman numeral ("פרק II")
    if not prefix:
        before, after = _LATIN_WORD_BEFORE.search(text[:m.start()]), _LATIN_WORD_AFTER.search(text[m.end():])
        # Beside an English word it is part of an English phrase ("the CNN report"); another
        # abbreviation beside it doesn't count ("BBC ו-CNN").
        if any(w and not w.group(1).replace(".", "").isupper() for w in (before, after)):
            return m.group(0)
        if not _HEBREW_NEAR.search(text[max(m.start() - 40, 0):m.end() + 40]):
            return m.group(0)  # no Hebrew around it
    if letters in ACRONYM_WORDS:
        return prefix + ACRONYM_WORDS[letters]
    if len(letters) > 5 or not spell:
        return m.group(0)
    return prefix + "-".join(LETTER_NAMES[c] for c in letters)


def _expand_date(m: re.Match) -> str:
    prefix, day, month, year = m.group(1) or "", int(m.group(2)), int(m.group(3)), int(m.group(4))
    if not (1 <= day <= 31 and 1 <= month <= 12):
        return m.group(0)
    if len(m.group(4)) == 2:
        year += 2000
    return prefix + num2words.expand_date(day, month, year)


def _reorder_iso_date(m: re.Match) -> str:
    year, month, day = m.groups()
    return f"{day}/{month}/{year}" if 1 <= int(day) <= 31 and 1 <= int(month) <= 12 else m.group(0)


def _language_at(text: str, start: int, end: int) -> str:
    if _in_english(text, start, end)[0]:
        return "en"
    return "ar" if _in_arabic(text, start, end) else "he"


def _expand_year_range(m: re.Match) -> str:
    """"1990-2000" -> "nineteen ninety to two thousand", "אלף תשע מאות ותשעים עד אלפיים"."""
    prefix, first, second = m.groups()
    start = int(first)
    end = int(second) if len(second) == 4 else start // 100 * 100 + int(second)
    if not start < end <= 2099:
        return m.group(0)
    lang = _language_at(m.string, m.start(2), m.end(3))
    if lang == "en":
        years = [num2words_en(y, to="year") for y in (start, end)]
    elif lang == "ar":
        years = [_arabic(y) for y in (start, end)]
    else:
        years = [num2words.expand_year(y) for y in (start, end)]
    return f"{prefix or ''}{years[0]} {RANGE_WORD[lang]} {years[1]}"


def _expand_phone(m: re.Match) -> str:
    """"054-123-4567" -> "zero five four, one two three, four five six seven" in English,
    and the same in Hebrew or Arabic words. A number with no separators is grouped 3-3-4."""
    prefix, number = m.groups()
    lang = _language_at(m.string, m.start(2), m.end(2))
    groups = re.findall(r"\d+", number)
    if len(groups) == 1:
        digits = groups[0]
        groups = [digits[:-7], digits[-7:-4], digits[-4:]]
    words = ("، " if lang == "ar" else ", ").join(" ".join(DIGITS[lang][int(d)] for d in group) for group in groups)
    return (prefix or "") + (PLUS[lang] + " " if number.startswith("+") else "") + words


def _hebrew_count(n: int, one: str, many: str, gender: str) -> str:
    if n == 1:
        return f"{one} {num2words.cardinal(1, gender)}"
    return f"{num2words.cardinal(n, gender, construct=n == 2)} {many}"


def _expand_hebrew_money(m: re.Match) -> str:
    """"49.90 ₪" -> "ארבעים ותשעה שקלים ותשעים אגורות", "1 ₪" -> "שקל אחד"."""
    prefix, symbol, whole, cents, whole2, cents2, symbol2, word = m.groups()
    symbol = symbol or symbol2 or HEBREW_CURRENCY_WORDS[word]
    whole, cents = int((whole or whole2).replace(",", "")), cents or cents2
    if whole >= 1_000_000:  # past what cardinal() reads; the general rules below still do
        return m.group(0)
    one, many, cent_one, cent_many = HEBREW_MONEY[symbol]
    if word and whole != 1:
        many = word  # "3 דולרים" stays "דולרים"
    parts = []
    if whole or not cents or not int(cents):
        parts.append(_hebrew_count(whole, one, many, num2words.MASC))
    if cents and int(cents):
        gender = num2words.FEM if cent_one in FEMININE_CENTS else num2words.MASC
        parts.append(_hebrew_count(int(cents.ljust(2, "0")), cent_one, cent_many, gender))
    return (prefix or "") + " ו".join(parts)


def _in_english(text: str, start: int, end: int) -> tuple[bool, str]:
    """Whether the number at text[start:end] is in English, and the word before it."""
    before = _WORD_BEFORE.search(text[max(0, start - 200) : start])
    after = _WORD_AFTER.search(text[end:])
    word = before.group(1).lower() if before else ""
    english = _LATIN.match(after.group(1)) if after else before and _LATIN.match(word)
    return bool(english) or _english_around(text, start), word


def _english_around(text: str, pos: int) -> bool:
    """Whether the sentence at pos is English: Latin letters and no Hebrew or Arabic. With no
    letters in it, its line decides, then the whole text."""
    start = text.rfind("\n", 0, pos) + 1
    end = text.find("\n", pos)
    line = text[start : len(text) if end < 0 else end]
    pos -= start
    sentence_start = max((m.end() for m in _SENTENCE_END.finditer(line, 0, pos)), default=0)
    sentence_end = _SENTENCE_END.search(line, pos)
    for scope in (line[sentence_start : sentence_end.end() if sentence_end else len(line)], line, text):
        if _ANY_LETTER.search(scope):
            return bool(_LATIN.search(scope)) and not _NOT_ENGLISH_LETTER.search(scope)
    return False


def _in_arabic(text: str, start: int, end: int) -> bool:
    """Whether the number at text[start:end] is in Arabic, going by the nearest letter."""
    letter = _LETTER_AFTER.search(text[end:]) or _LETTER_BEFORE.search(text[max(0, start - 200) : start])
    return bool(letter and _ARABIC_LETTER.match(letter.group(1)))


def _arabic(n: int, alone: bool = True) -> str:
    """num2words ends 200, 2000, 2,000,000 with the form used before a noun ("مئتا كتاب");
    a number on its own, like a year, is "ألفان". Inside a number ("مئتا ألف") it stays short."""
    words = num2words_en(n, lang="ar").split(" ")
    if alone and words[-1] in ARABIC_DUALS:
        words[-1] += "ن"
    return " ".join(words)


def _expand_arabic_date(m: re.Match) -> str:
    day, month, year = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if not (_in_arabic(m.string, m.start(), m.end()) and 1 <= day <= 31 and 1 <= month <= 12):
        return m.group(0)
    return f"{_arabic(day)} {ARABIC_MONTHS[month - 1]} {_arabic(year + (2000 if len(m.group(3)) == 2 else 0))}"


def _arabic_sentence(text: str, start: int, end: int) -> bool:
    """As _in_arabic, but past English words: whether Arabic, not Hebrew, is around text[start:end]."""
    letter = _NEXT_SCRIPT.search(text[end:end + 200]) or _LAST_SCRIPT.search(text[max(0, start - 200) : start])
    if not letter:  # a sentence of only a number goes on in the language before it
        ends = [m.end() for m in _SENTENCE_BREAK.finditer(text, 0, start)]
        rest = _SENTENCE_BREAK.search(text, end)
        if ends and not _ANY_LETTER.search(text[ends[-1] : rest.start() if rest else len(text)]):
            letter = _LAST_LETTER.search(text[max(0, ends[-1] - 200) : ends[-1]])
    return bool(letter and _ARABIC_LETTER.match(letter.group(1)))


def _expand_arabic_pair(m: re.Match) -> str:
    if not _in_arabic(m.string, m.start(), m.end()):
        return m.group(0)
    a, slash, b = int(m.group(1)), m.group(2) == "/", int(m.group(3))
    head = m.string[max(0, m.start() - 40) : m.start()]
    before = _LAST_ARABIC_WORD.search(head)
    before = before.group(1) if before else ""
    dated = before in ARABIC_DATE_BEFORE or slash and (
        before in ARABIC_SLASH_DATE_BEFORE or head.endswith((f"ب{JOINT}", f"ل{JOINT}")))
    if dated and 1 <= a <= 31 and 1 <= b <= 12:
        return f"{_arabic(a)} {ARABIC_MONTHS[b - 1]}"
    if not slash:
        return m.group(0)  # a decimal number
    return ARABIC_FRACTIONS.get((a, b)) or f"{_arabic(a)} على {_arabic(b)}"


def _expand_arabic_number(m: re.Match) -> str:
    if not _in_arabic(m.string, m.start(2), m.end(2)):
        return m.group(0)
    cur_before, number, minutes, percent, cur_after = m.groups()
    whole, _, fraction = number.replace(",", "").partition(".")
    before_noun = bool(cur_before or cur_after or percent or _ARABIC_WORD_NEXT.match(m.string, m.end()))
    words = _arabic(int(whole), alone=bool(fraction or minutes) or not before_noun)
    if minutes:
        words += " و " + _arabic(int(minutes)) if int(minutes) else ""
    if fraction:
        words += " فاصلة " + " ".join(_arabic(int(d)) for d in fraction)
    if percent:
        words += " بالمئة"
    currency = cur_before or cur_after
    return f"{words} {ARABIC_CURRENCY[currency]}" if currency else words


def _expand_english_date(m: re.Match) -> str:
    day, sep, month, year = int(m.group(1)), m.group(2), int(m.group(3)), m.group(4)
    english, before = _in_english(m.string, m.start(), m.end())
    if not (english and 1 <= day <= 31 and 1 <= month <= 12) or not (year or sep == "/" and before in DATE_BEFORE):
        return m.group(0)
    words = f"the {num2words_en(day, to='ordinal')} of {MONTHS[month - 1]}"
    if year:
        words += " " + num2words_en(int(year) + (2000 if len(year) == 2 else 0), to="year")
    return words


def _expand_list_item(m: re.Match) -> str:
    """"2. Open the app" -> "2: Open the app.": a number alone as a sentence often comes out
    garbled, and an item with no full stop runs into the next item's number. Of colon, comma,
    dash and semicolon, Whisper heard the number best after a colon: 12 of 12 with a clone."""
    number, item = m.groups()
    return f"{number}: {item}" + ("" if item[-1] in ".!?؟…:;," else ".")


# --- Units after a number in Hebrew ("16GB", "3.5 GHz", "5km"): the number was read and the unit left
# glued to it, unread ("שש עשרהGB"). The unit is written as its Hebrew name, apart from the number.
HEBREW_UNITS = {
    "GB": "ג'יגה-בייט", "MB": "מגה-בייט", "KB": "קילו-בייט", "TB": "טרה-בייט",
    "GHz": "ג'יגה-הרץ", "MHz": "מגה-הרץ", "kHz": "קילו-הרץ", "Hz": "הרץ",
    "Gbps": "ג'יגה-ביט לשנייה", "Mbps": "מגה-ביט לשנייה", "Kbps": "קילו-ביט לשנייה", "kbps": "קילו-ביט לשנייה",
    "km": "קילומטר", "cm": "סנטימטר", "mm": "מילימטר", "m": "מטר",
    "kg": "קילוגרם", "mg": "מיליגרם", "g": "גרם", "ml": "מיליליטר",
    "kWh": "קילו-ואט שעה", "kW": "קילו-ואט", "W": "ואט", "V": "וולט", "mAh": "מילי-אמפר שעה",
    "MP": "מגה-פיקסל", "px": "פיקסלים", "fps": "פריימים לשנייה", "G": "ג'י", "K": "קיי",
}
_NOT_COUNTED = {"G", "K", "px", "fps"}  # "2G" is a name, not two of something
_HEBREW_UNIT = re.compile(
    rf"(?<![\w.,:/])(?:([{PREFIXES}]{{1,3}})-)?(\d+(?:\.\d+)?)( ?)"
    rf"({'|'.join(sorted(HEBREW_UNITS, key=len, reverse=True))})(?![A-Za-z\d])"
)


def _expand_hebrew_unit(m: re.Match) -> str:
    prefix, number, space, unit = m.group(1) or "", m.group(2), m.group(3), m.group(4)
    if (space and len(unit) == 1) or _english_around(m.string, m.start(2)):
        return m.group(0)  # "כיתה 5 G"; in English the unit stays as written
    name = HEBREW_UNITS[unit]
    if unit not in _NOT_COUNTED:  # the units are masculine: "טרה-בייט אחד", "שני טרה-בייט"
        if number == "1":
            return f"{prefix}{name} אחד"
        if number == "2":
            return f"{prefix}שני {name}"
    if "." in number:  # put into words here: left as digits, "ב-3.5" is later taken for a date (3 May)
        whole, fraction = number.split(".")
        said = num2words.normalize_numbers
        if fraction == "5":
            words = "חצי" if whole == "0" else f"{said(whole)} וחצי"
        else:
            words = f"{said(whole)} נקודה {' '.join(said(d) for d in fraction) if fraction[0] == '0' else said(fraction)}"
        return f"{prefix}{words} {name}"
    return f"{prefix + '-' if prefix else ''}{number} {name}"


def _split_glued_number(m: re.Match) -> str:
    """"16GB" -> "16 GB", so the number gets read; only in English, "1990s" -> "nineteen nineties".
    In Hebrew the parts are set apart too, capital letters as their names: "A4" -> "איי 4"."""
    word = m.group(0)
    if _ORDINAL.fullmatch(word):
        return word
    if _arabic_sentence(m.string, m.start(), m.end()):
        return " ".join(_GLUED_PARTS.findall(word))
    if not _english_around(m.string, m.start()):
        return " ".join("-".join(LETTER_NAMES[c] for c in part) if part.isupper() and len(part) <= 5 else part
                        for part in _GLUED_PARTS.findall(word))
    decade = _DECADE.fullmatch(word)
    if decade:
        if decade.group(1) in ROUND_PLURAL:
            return ROUND_PLURAL[decade.group(1)]
        words = num2words_en(int(decade.group(1)), to="year")
        return words[:-1] + "ies" if words.endswith("y") else words + "s"
    return " ".join(CLOCK.get(part.lower(), part) for part in _GLUED_PARTS.findall(word))


def _english_fraction(a: int, b: int, mixed: bool) -> str | None:
    """"3/4" -> "three quarters", "1 1/2" -> "and a half"; None when it isn't a fraction."""
    if a >= b or b not in FRACTION_DENOMINATORS:
        return None
    name = FRACTION_NAMES.get(b) or num2words_en(b, to="ordinal")
    if a > 1:
        name = "halves" if name == "half" else name + "s"
    count = "a" if mixed and a == 1 else num2words_en(a)
    return f"{'and ' if mixed else ''}{count} {name}"


def _expand_english_pair(m: re.Match) -> str:
    if not _in_english(m.string, m.start(), m.end())[0]:
        return m.group(0)
    whole, a, b = m.group(1), int(m.group(2)), int(m.group(3))
    words = _english_fraction(a, b, bool(whole)) or f"{num2words_en(a)}{' over ' if a < b else ' '}{num2words_en(b)}"
    return f"{num2words_en(int(whole))} {words}" if whole else words


def _english_count(n: int, unit: str) -> str:
    plural = unit if n == 1 else ENGLISH_PLURAL.get(unit, unit + "s")
    return f"{num2words_en(n)} {plural}"


def _expand_english(m: re.Match) -> str:
    english, before = _in_english(m.string, m.start(), m.end())
    if not english:
        return m.group(0)
    cur_before, whole, fraction, minutes, ordinal, percent, cur_after = m.groups()
    n = int(whole.replace(",", ""))
    currency = cur_before or cur_after
    if currency and not (minutes or ordinal or percent):
        main, small = ENGLISH_CURRENCY[currency]
        words = _english_count(n, main)
        if fraction and int(fraction):
            words += " and " + _english_count(int(fraction.ljust(2, "0")[:2]), small)
        return words
    if minutes and not fraction:
        tail = "o'clock" if minutes == "00" else ("oh " if minutes[0] == "0" else "") + num2words_en(int(minutes))
        return f"{num2words_en(n)} {tail}"
    if ordinal and not fraction:
        return num2words_en(n, to="ordinal")
    if fraction:
        words = f"{num2words_en(n)} point " + " ".join(num2words_en(int(d)) for d in fraction)
    elif "," not in whole and 1100 <= n <= 2099 and before in YEAR_BEFORE:
        words = num2words_en(n, to="year")
    else:
        words = num2words_en(n)
    words = words.replace(",", "")  # "one thousand, two hundred": no pause in the middle
    return words + " percent" if percent else words


def normalize(text: str, spell_latin: bool = True) -> str:
    """Abbreviations, currency, dates and numbers into words: English or Arabic words for a
    number in those languages, Hebrew for the rest. spell_latin: "CNN" as its letters' Hebrew names."""
    for pattern, reading in _ABBREVIATION_PATTERNS:
        text = pattern.sub(lambda m, r=reading: m.group(1) + r, text)
    text = _LIST_ITEM.sub(_expand_list_item, text)
    text = _MAQAF_NUMBER.sub(lambda m: m.group(1) + "-", text)
    text = _ARABIC_PREFIX.sub(lambda m: m.group(1) + JOINT if m.group(0) else "", text)
    text = _ISO_DATE.sub(_reorder_iso_date, text)
    text = _PHONE.sub(_expand_phone, text)
    text = _YEAR_RANGE.sub(_expand_year_range, text)
    text = _ARABIC_DATE.sub(_expand_arabic_date, text)
    text = _ARABIC_PAIR.sub(_expand_arabic_pair, text)
    text = _ARABIC_NUMBER.sub(_expand_arabic_number, text).replace(JOINT, "")
    text = _HEBREW_UNIT.sub(
        lambda m: m.group(0) if _arabic_sentence(m.string, m.start(), m.end()) else _expand_hebrew_unit(m), text)
    text = _ACRONYM.sub(lambda m: _expand_acronym(m, spell_latin), text)
    text = _GLUED_NUMBER.sub(_split_glued_number, text)
    text = _ENGLISH_DATE.sub(_expand_english_date, text)
    text = _ENGLISH_PAIR.sub(_expand_english_pair, text)
    # Whatever is left in an Arabic sentence, before the English and Hebrew rules take it ("3:2", "16 GB")
    text = re.sub(r"\d+", lambda m: _arabic(int(m.group(0))) if len(m.group(0)) < 16
                  and _arabic_sentence(m.string, m.start(), m.end()) else m.group(0), text)
    text = _ENGLISH_NUMBER.sub(_expand_english, text)
    text = _HEBREW_MONEY.sub(_expand_hebrew_money, text)
    text = _SCALE_CURRENCY.sub(lambda m: f"{m.group(1)} {CURRENCY[m.group(2)]}", text)
    text = _CURRENCY_BEFORE.sub(lambda m: f"{m.group(2)} {CURRENCY[m.group(1)]}", text)
    text = _CURRENCY_AFTER.sub(lambda m: f"{m.group(1)} {CURRENCY[m.group(2)]}", text)
    text = _DATE.sub(_expand_date, text)
    return num2words.normalize_numbers(text)


def prepare(text: str, dictionary: Dictionary, normalize_text: bool = True, spell_latin: bool = True) -> str:
    """The dictionary first, so a user's entry beats the built-in abbreviations."""
    text = dictionary.apply(text)
    return normalize(text, spell_latin) if normalize_text else text


STRESS_MARK = "\u05ab"  # on the first letter of the stressed syllable ("ole", as Phonikud and BlueV3 write it)


def prepare_for(engine, text: str, dictionary: Dictionary, normalize_text: bool = True) -> str:
    """The text as this engine reads it best: engines say what they take with reads_stress (the stress
    mark; it is noise to the others) and reads_latin_letters ("CNN" as it is written)."""
    text = prepare(text, dictionary, normalize_text, not getattr(engine, "reads_latin_letters", False))
    return text if getattr(engine, "reads_stress", False) else text.replace(STRESS_MARK, "")
