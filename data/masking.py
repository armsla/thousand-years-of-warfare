import re

YEAR = re.compile(r"\b(1\d{3}|20[0-2]\d)('?s)?\b")
CENTURY = re.compile(r"\b\d{1,2}(st|nd|rd|th)[- ]centur(y|ies)\b", re.I)
ORD = "first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth|thirteenth|fourteenth|fifteenth|sixteenth|seventeenth|eighteenth|nineteenth|twentieth|twenty-first"
CENTURY_WORDS = re.compile(rf"\b({ORD})[- ]centur(y|ies)\b", re.I)

def mask(text):
    text = CENTURY_WORDS.sub("[CENTURY]", text)
    return CENTURY.sub("[CENTURY]", YEAR.sub("[YEAR]", text))