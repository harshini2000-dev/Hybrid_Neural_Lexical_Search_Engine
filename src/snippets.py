"""Query-focused snippets and HTML-safe term highlighting."""
import re

from markupsafe import Markup, escape

STOPWORDS = frozenset(
    "a an and are as at be by can do does for from how in is it of on or that the "
    "this to was were what when where which who why with".split()
)


def _term_pattern(query: str):
    """Regex matching any meaningful query word as a whole word, or None."""
    terms = {t for t in re.findall(r"\w+", query.lower()) if t not in STOPWORDS}
    if not terms:
        return None
    alternatives = "|".join(map(re.escape, sorted(terms, key=len, reverse=True)))
    return re.compile(rf"(?<!\w)(?:{alternatives})(?!\w)", re.IGNORECASE)


def highlight(text: str, query: str) -> Markup:
    """Escape text and wrap query words in <mark> tags."""
    pattern = _term_pattern(query)
    if pattern is None:
        return escape(text)
    parts, end = [], 0
    for match in pattern.finditer(text):
        parts.append(escape(text[end:match.start()]))
        parts.append(Markup("<mark>{}</mark>").format(match.group()))
        end = match.end()
    parts.append(escape(text[end:]))
    return Markup("").join(parts)


def make_snippet(text: str, query: str, width: int = 240) -> Markup:
    """Highlighted window of about `width` characters with the most distinct query words.

    Falls back to the start of the document when no word matches.
    """
    pattern = _term_pattern(query)
    matches = list(pattern.finditer(text)) if pattern else []
    start, best = 0, (0, 0)
    for match in matches:
        left = max(0, match.start() - width // 4)
        inside = [m.group().lower() for m in matches
                  if m.start() >= left and m.end() <= left + width]
        score = (len(set(inside)), len(inside))
        if score > best:
            start, best = left, score
    end = min(len(text), start + width)
    # Don't cut words in half
    if start > 0:
        space = text.find(" ", start)
        if 0 <= space < start + width // 4:
            start = space + 1
    if end < len(text):
        space = text.rfind(" ", start, end)
        if space > start:
            end = space
    prefix = "… " if start > 0 else ""
    suffix = " …" if end < len(text) else ""
    return Markup(prefix) + highlight(text[start:end], query) + Markup(suffix)