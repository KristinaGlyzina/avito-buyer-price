import re
from functools import lru_cache
from typing import NamedTuple


class Token(NamedTuple):
    text: str
    start: int
    end: int


TAGS = re.compile(r"<[^<>\n]*>|\\u[0-9a-fA-F]{4}|https?://\S+")
DIGITS = r"\d+(?:(?:[.,]\d+)|(?:[ '’\u00a0\u202f]\d{3}(?!\d)))*"
TOKEN = re.compile(rf"{DIGITS}|[а-яёa-z]+|[^\s]", re.I)
SCALES = {
    **dict.fromkeys("к k т t тр тыс тысяча тысячи тысячу тысяч тыща тыщи тыщ тыщу".split(), 1_000),
    **dict.fromkeys("м мл млн мил мр миллион миллиона миллионов мильон лям ляма лямов лимон".split(), 1_000_000),
    **dict.fromkeys("млрд миллиард миллиарда миллиардов".split(), 1_000_000_000),
}
CURRENCIES = set("₽ $ € р p руб рубль рубля рублей рэ евро доллар доллара долларов".split())
NUMBER_WORDS = {word: start + step * offset for start, step, words in [
    (1, 1, "один два три четыре пять шесть семь восемь девять десять одиннадцать двенадцать тринадцать "
           "четырнадцать пятнадцать шестнадцать семнадцать восемнадцать девятнадцать"),
    (20, 10, "двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто"),
    (100, 100, "сто двести триста четыреста пятьсот шестьсот семьсот восемьсот девятьсот"),
] for offset, word in enumerate(words.split())}
NUMBER_WORDS.update(одна=1, одну=1, две=2, полтора=1.5, полторы=1.5, сотку=100,
                    полтинник=50, полмиллиона=500_000)


def mask(text):
    return TAGS.sub(lambda match: " " * len(match[0]), text)


def shape(text):
    return re.sub(r"\d+", "@", text.lower())


def numeric_value(token):
    groups = re.split(r"[.,]", re.sub(r"[\s'’]", "", token))
    if sum(map(len, groups)) >= 30:
        return 0
    if all(len(group) == 3 for group in groups[1:]):
        return float("".join(groups))
    return float(groups[0] + "." + "".join(groups[1:]))


def read_number(words, index):
    word = words[index]
    if word[0].isdecimal():
        return index + 1, numeric_value(word)
    if word not in NUMBER_WORDS:
        return index, 0
    value = NUMBER_WORDS[word]
    index += 1
    for size in (100, 10):
        if index == len(words) or value < size or value % size:
            continue
        next_value = NUMBER_WORDS.get(words[index], 0)
        if 0 < next_value < size:
            value += next_value
            index += 1
    return index, value


def amount_prefixes(words, start):
    end, base = read_number(words, start)
    if end > start:
        yield end, base, base
        if end < len(words) and words[end] == "." and "." in words[end - 1]:
            yield end + 1, base, base
    elif words[start] in SCALES and len(words[start]) > 2:
        end, base = start, 1
    else:
        return

    amount = base
    if end < len(words) and words[end] in SCALES:
        scale = SCALES[words[end]]
        amount = base * scale
        end += 1
        yield end, base, amount
        if end < len(words) and words[end] == ".":
            end += 1
            yield end, base, amount
        if scale == 1_000_000 and end < len(words):
            tail_end, tail = read_number(words, end)
            if 0 < tail < 1000:
                amount += tail * 1000
                end = tail_end
                yield end, base, amount
                if end < len(words) and SCALES.get(words[end]) == 1000:
                    end += 1
                    yield end, base, amount
    if end < len(words) and words[end] in CURRENCIES:
        yield end + 1, base, amount
        if end + 1 < len(words) and words[end + 1] == "." and words[end].isalpha():
            yield end + 2, base, amount


def tokenize_with_offsets(text):
    return [Token(match.group(), match.start(), match.end()) for match in TOKEN.finditer(text)]


def parse_amounts(text):
    tokens = tokenize_with_offsets(text)
    words = [token.text.lower() for token in tokens]
    for start, token in enumerate(tokens):
        for end, base, amount in amount_prefixes(words, start):
            yield token.start, tokens[end - 1].end, base, amount


def spans(text):
    return sorted({(start, end) for start, end, _, _ in parse_amounts(text)})


@lru_cache(maxsize=32768)
def magnitude(text):
    for start, end, base, amount in parse_amounts(text):
        if start == 0 and end == len(text):
            return base, amount
    return 0, 0
