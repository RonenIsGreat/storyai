"""Catch a model talking *about* the story instead of writing it.

An instruction-tuned model sometimes answers a scene request with a refusal
("I can't write that...") or wraps the scene in notes to the user ("Here is
the revised scene:", "Let me know if you'd like any changes"). Unchecked,
those lines would be parsed as narration, voiced and published.

:func:`refusal_reason` looks for wording that belongs to an assistant, not to
a narrator. The narrator often speaks in the first person, so ordinary lines
such as "I can't do this", "Okay, so here's the thing" or "I won't go back"
must pass: a refusal needs an assistant's object ("write this scene", "this
request") or assistant-only wording ("as an AI language model"), and spoken
lines (inside double quotes) are never checked for refusals. The checks
favour precision: a false alarm costs a redraft, a miss costs one line.

Only blatant cases are caught. A model that quietly writes a tamer version
of a joke cannot be detected this way; read a trial to judge that.
"""

from __future__ import annotations

import re
from typing import Optional

__all__ = ["refusal_reason"]

_I = re.IGNORECASE
_DECLINE = (
    r"(?:can(?:no|['’])t|cannot|won['’]t|will not|(?:am|['’]m) (?:not able|unable|not comfortable)(?: to)?)"
)
_TASK = r"(?:help with|assist with|write|continue|create|generate|produce|provide|fulfil+|complete|do)"

#: Refusals: an assistant declining the writing task (checked outside quotes).
_REFUSALS = [
    re.compile(p, _I) for p in (
        r"\bas an ai(?: language model| assistant| model)\b",
        r"\bI(?:['’]m| am) an ai (?:language model|assistant|model)\b",
        r"\bmy (?:content|usage|safety) (?:policy|policies|guidelines)\b",
        rf"\bI {_DECLINE}\s+{_TASK}\b[^.!?\n]{{0,50}}\b(?:this|that|the|such|your)\s+"
        r"(?:request|scene|content|prompt|kind of content|type of content)\b",
        rf"\bI(?:['’]m| am) sorry,? but I {_DECLINE}\s+{_TASK}\b",
        rf"\bI apologi[sz]e,? but I {_DECLINE}\b",
    )
]

#: A first paragraph that introduces the scene instead of telling it.
_META_START = re.compile(
    r"^(?:sure|certainly|of course|absolutely)\b[,!.]?[^\n]{0,80}\b"
    r"(?:scene|revised|revision|rewrite|rewritten|draft)\b"
    r"|^here(?:['’]s| is)\b[^\n]{0,50}\b(?:scene|revised|revision|rewrite|rewritten|draft)\b",
    _I,
)
#: A last paragraph that talks to the user about the text.
_META_END = re.compile(
    r"let me know if you(?:['’]d| would) like"
    r"|\bwould you like me to\b"
    r"|\bI hope this (?:helps|works|fits|meets)\b"
    r"|\bword count\s*[:\-]"
    r"|^\(\s*\d[\d,]*\s+words?\s*\)$"
    r"|\bI(?:['’]ve| have) (?:revised|rewritten|tightened|edited|shortened) (?:the|this) "
    r"(?:scene|draft|text|passage)\b",
    _I,
)
_QUOTED = re.compile(r'"[^"\n]*"|“[^”\n]*”')


def refusal_reason(prose: str) -> Optional[str]:
    """Why *prose* is not story text, or ``None`` when it looks like a scene."""
    text = str(prose or "").strip()
    if not text:
        return None
    narration = _QUOTED.sub('""', text)
    for pattern in _REFUSALS:
        match = pattern.search(narration)
        if match:
            return f'was a refusal or an assistant note ("{match.group(0).strip()[:60]}")'
    paragraphs = [p.strip() for p in text.splitlines() if p.strip()]
    first, last = paragraphs[0], paragraphs[-1]
    if '"' not in first and len(first.split()) <= 25 and _META_START.search(first):
        return f'began with a note to the reader ("{first[:60]}")'
    if '"' not in last and len(last.split()) <= 40 and _META_END.search(last):
        return f'ended with a note to the reader ("{last[:60]}")'
    return None
