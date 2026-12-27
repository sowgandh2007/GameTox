"""Recover disguised spellings without changing the fitted TF-IDF vocabulary.

A token must match a whole, reviewed spelling. A match changes only the input
to the selected classifier. It does not assign a toxicity label.
"""
import re
import unicodedata

# Avoid substring matches and very short aliases such as "fk" and "ass".
_WORDS = """
fuck fucker fuckers fucking fuckin fucked fucks motherfucker motherfucking
shit shitty bullshit dogshit shithead asshole dumbass dick dickhead
bitch bitches cunt bastard trash noob noobs idiot idiots stupid useless
moron morons retard retarded dumb loser sucks suck stfu wtf
""".split()
_SPELLINGS = {word: word for word in _WORDS}
_SPELLINGS.update({
    "fck": "fuck", "fuk": "fuck", "fvck": "fuck", "phuck": "fuck",
    "fking": "fucking", "fcking": "fucking", "fuking": "fucking",
    "fvcking": "fucking", "fcker": "fucker", "fcked": "fucked",
    "btch": "bitch",
})

# Require four remaining letters except for two common abbreviations.
# Other short forms collide with ordinary words ("cant" and "cunt").
_SHORT = {}
for _word in _WORDS:
    for _i, _letter in enumerate(_word):
        if _letter in "aeiou" and (len(_word) >= 5 or _word in {"shit", "noob"}):
            _short = _word[:_i] + _word[_i + 1:]
            _SHORT.setdefault(_short, set()).add(_word)
_PREFIXES = {w[:i] for w in (*_SPELLINGS, *_SHORT) for i in range(len(w) + 1)}
_SUBSTITUTES = {
    "0": "o", "1": "il", "2": "z", "3": "e", "4": "a", "5": "s",
    "7": "t", "8": "b", "9": "g", "@": "ao", "$": "s", "!": "i",
}
# Only use lookalikes when a complete word matches.
_LOOKALIKES = str.maketrans("аесіхокурѕт", "aecixokypst")
_FORMAT = re.compile(r"[\u00ad\u200b-\u200f\u2060\ufeff\ufe0e\ufe0f]")
_SEPARATORS = re.compile(r"[._*~#/\\|+\-]+")
_PART = r"(?:[^\W_]|[@$])"
_TOKEN = re.compile(rf"{_PART}+(?:[.!_*~#/\\|+\-]+{_PART}+)*")
_SPACED = re.compile(rf"(?<![\w@$]){_PART}(?:[ \t]+{_PART}){{2,15}}(?![\w@$])")
_MAX_NOISE = 4


def _match(compact):
    """Dynamic programming over viable prefixes. Only digits may be skipped."""
    states = {"": 0}
    for char in compact:
        following = {}

        def keep(candidate, cost):
            if cost < following.get(candidate, _MAX_NOISE + 1):
                following[candidate] = cost

        for prefix, cost in states.items():
            for letter in _SUBSTITUTES.get(char, char):
                if prefix + letter in _PREFIXES:
                    keep(prefix + letter, cost)
                if prefix.endswith(letter):
                    keep(prefix, cost)  # repeated character
            if char.isdecimal() and cost < _MAX_NOISE:
                keep(prefix, cost + 1)
        if not following:
            return None
        states = following

    matches = []
    for word, cost in states.items():
        if word in _SPELLINGS:
            matches.append((cost, _SPELLINGS[word]))
        elif cost >= 2 and word in _SHORT:
            matches.extend((cost + 1, full) for full in _SHORT[word])
    if matches:
        best = min(cost for cost, _ in matches)
        words = {word for cost, word in matches if cost == best}
        if len(words) == 1:
            return words.pop()
    return None


def _decode(token):
    if len(token) > 64:
        return None
    if token.isascii() and token.isalpha() and not re.search(r"(.)\1", token):
        return _SPELLINGS.get(token)
    folded = "".join(c for c in unicodedata.normalize("NFKD", token.translate(_LOOKALIKES))
                     if not unicodedata.combining(c))
    if re.fullmatch(r"f(?:[*#_]{1,3}|[!@*#_]c)k", folded):
        return "fuck"
    if re.fullmatch(r"sh[*#_|]t", folded):
        return "shit"
    compact = _SEPARATORS.sub("", folded)
    # In a gaming context "sh0t" is a plausible spelling of "shot".
    if re.fullmatch(r"\d*sh0+t\d*", compact):
        return None
    if sum(c.isalpha() for c in compact) < 2:
        return None
    return _match(compact)


def recover_spelling(text):
    """Return the text for rescoring. Leave unrelated chat and stats alone."""
    def spaced(match):
        token = re.sub(r"[ \t]+", ".", match.group())
        return _decode(token) or match.group()

    text = _FORMAT.sub("", unicodedata.normalize("NFKC", text.lower().strip()))
    text = _SPACED.sub(spaced, text)
    return _TOKEN.sub(lambda m: _decode(m.group()) or m.group(), text).strip()
