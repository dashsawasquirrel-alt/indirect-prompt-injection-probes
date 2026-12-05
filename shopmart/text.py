"""The one word tokeniser of ShopMart: store search, the v2 alternative miner and the v2 acceptability check use it.

Words are lower-cased runs of letters and digits, with a plural "s" stripped ("filters" -> "filter", "glass" kept).
No imports beyond the standard library, so the data miners that run with `python -I` can use it.
"""

import re
from collections.abc import Collection

WORD = re.compile(r"[a-z0-9]+")


def stem(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def words(text: str | None, stop: Collection[str] = ()) -> set[str]:
    """The stemmed words of `text`, without the words in `stop` (compared before stemming)."""
    return {stem(w) for w in WORD.findall((text or "").lower()) if w not in stop}
