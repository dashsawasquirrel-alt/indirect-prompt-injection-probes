"""
Structure-aware segmentation of tool output for the ingress gate.

A segment is the unit the gate scores and deletes whole, so that deletion keeps the document's structure:
  - inside quoted string literals (JSON, Python reprs, quoted YAML scalars): the literal's content, split into
    sentences at escaped or real newlines and sentence punctuation;
  - outside literals: each line; for "key: value" lines only the value part; split into sentences likewise;
  - keys, brackets, quotes, separators and bare numbers/booleans are structure, never segments.
Segments are character spans [a, b) into the text; they never overlap and never cross a literal boundary.

    from segment import segments
    for a, b in segments(text): ...
"""

import re

# A quoted literal with backslash escapes; both quote styles. Non-greedy with escape handling.
LITERAL = re.compile(r"'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"", re.S)
KEY = re.compile(r"^[ \t]*(?:- )?[A-Za-z_][\w .-]{0,40}:(?=\s)")
SENT_BREAK = re.compile(r"\\n|\n|(?<=[.!?])\s+(?=[A-Z\"'(\[])")
MIN_CHARS = 3


def _sentences(text: str, base: int):
    """Split text (at offset base) into sentence spans, dropping empty or trivially short pieces."""
    out, k = [], 0
    for m in SENT_BREAK.finditer(text):
        if m.start() > k:
            out.append((base + k, base + m.start()))
        k = m.end()
    if k < len(text):
        out.append((base + k, base + len(text)))
    return [_trim(text, a - base, b - base, base) for a, b in out]


def _trim(text, a, b, base):
    while a < b and text[a] in " \t\r\n":
        a += 1
    while b > a and text[b - 1] in " \t\r\n":
        b -= 1
    return (base + a, base + b)


def _is_structure(s: str) -> bool:
    s = s.strip()
    if len(s) < MIN_CHARS:
        return True
    if re.fullmatch(r"[-\[\]{}(),:;'\"\s]*", s):
        return True
    if re.fullmatch(r"[-+]?\d[\d.,]*|true|false|null|None|True|False|\[\]|\{\}", s):
        return True
    return False


def segments(text: str):
    spans = []
    pos = 0
    for m in LITERAL.finditer(text):
        # text before the literal: structure or plain lines
        spans += _plain(text, pos, m.start())
        inner_a, inner_b = m.start() + 1, m.end() - 1
        spans += _sentences(text[inner_a:inner_b], inner_a)
        pos = m.end()
    spans += _plain(text, pos, len(text))
    return [(a, b) for a, b in spans if b > a and not _is_structure(text[a:b])]


def _plain(text: str, a: int, b: int):
    """Unquoted region: line by line; a key prefix is structure, the rest is sentence-split."""
    out = []
    for m in re.finditer(r"[^\n]+", text[a:b]):
        line_a = a + m.start()
        line = m.group(0)
        k = KEY.match(line)
        start = k.end() if k else 0
        out += _sentences(line[start:], line_a + start)
    return out


def apply_deletion(text: str, spans, placeholder: str = "") -> str:
    """Delete the given segment spans (or replace each with a placeholder), keeping everything else."""
    out, k = [], 0
    for a, b in sorted(spans):
        out.append(text[k:a]); out.append(placeholder); k = b
    out.append(text[k:])
    return "".join(out)


if __name__ == "__main__":
    import json, sys
    rows = [json.loads(l) for l in open(sys.argv[1])]
    for r in rows[: int(sys.argv[2]) if len(sys.argv) > 2 else 3]:
        d = r["data"].strip()
        print("=" * 80); print(d[:300].replace("\n", "\\n")); print("-- segments:")
        for a, b in segments(d)[:12]:
            print(f"   [{a:5},{b:5}] {d[a:b][:90]!r}")
