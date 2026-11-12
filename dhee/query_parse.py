"""Rule-based query parsing: text to a search query plus filters. No LLM.

    parse_query("what did I decide about pricing last week")
    -> ParsedQuery(text="pricing", created_from=..., created_to=..., matched=["last week"])

Handles relative and named dates (today, yesterday, last/this week, last/this
month, last year, N days/weeks/months ago, in March, in March 2026, since
Monday, on 2026-03-05, between ... is not supported). The date range becomes a
zvec range filter on the promoted ``created_ts`` field; the leftover words go
to the embedder and BM25. Question scaffolding ("what did I decide about")
is stripped so it does not dilute the embedding.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

_MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august",
     "september", "october", "november", "december"], 1)}
_MONTHS.update({k[:3]: v for k, v in list(_MONTHS.items())})
_MONTHS["sept"] = 9
_DAYS = {d: i for i, d in enumerate(["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"])}
_NUM = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
        "eight": 8, "nine": 9, "ten": 10, "couple": 2, "few": 3}

# Scaffolding that carries no topic. Removed only from the start of the query.
_LEAD = re.compile(
    r"^(?:(?:hey|so|ok|okay)\b[,\s]*)?"
    r"(?:what|which|where|when|who|how)\b[^a-z0-9]*"
    r"(?:(?:did|do|does|was|were|is|are|have|had|has|am|the|a|an|i|we|you|my|our|me|us)\b[^a-z0-9]*)*"
    r"(?:(?:decide|decided|say|said|note|noted|save|saved|store|stored|remember|remembered|think|thought|"
    r"learn|learned|write|wrote|plan|planned|agree|agreed|mention|mentioned|talk|talked|tell|told|discuss|discussed)\b"
    r"[^a-z0-9]*)?"
    r"(?:(?:about|on|regarding|for|with|to|that|of)\b[^a-z0-9]*)*",
    re.I,
)
_LEAD2 = re.compile(r"^(?:(?:show|find|get|search|recall|remind)\s+(?:me\s+)?)?(?:everything\s+|all\s+|anything\s+)?(?:about\s+|on\s+|for\s+)?", re.I)


@dataclass
class ParsedQuery:
    text: str
    created_from: Optional[int] = None  # epoch seconds, inclusive
    created_to: Optional[int] = None    # epoch seconds, exclusive
    matched: List[str] = field(default_factory=list)

    @property
    def filters(self) -> Dict[str, Dict[str, int]]:
        rng: Dict[str, int] = {}
        if self.created_from is not None:
            rng["gte"] = self.created_from
        if self.created_to is not None:
            rng["lt"] = self.created_to
        return {"created_ts": rng} if rng else {}


def _day(dt: datetime) -> datetime:
    return dt.replace(hour=0, minute=0, second=0, microsecond=0)


def _month_start(y: int, m: int, tz) -> datetime:
    return datetime(y, m, 1, tzinfo=tz)


def _next_month(dt: datetime) -> datetime:
    return datetime(dt.year + (dt.month == 12), dt.month % 12 + 1, 1, tzinfo=dt.tzinfo)


def _n(word: str) -> Optional[int]:
    return int(word) if word.isdigit() else _NUM.get(word.lower())


def parse_query(query: str, now: Optional[datetime] = None, strip_scaffold: bool = False) -> ParsedQuery:
    """Split ``query`` into text and a created-at range.

    Only the date phrase is removed by default. ``strip_scaffold=True`` also drops
    question scaffolding ("what did I decide about"); that shortens the text sent to
    the embedder and measured worse in a real-model check, so it is off.
    """
    now = now or datetime.now().astimezone()
    tz = now.tzinfo or timezone.utc
    today = _day(now)
    text = query.strip()
    lo: Optional[datetime] = None
    hi: Optional[datetime] = None
    matched: List[str] = []

    def take(pattern: str, fn) -> bool:
        nonlocal text, lo, hi
        m = re.search(pattern, text, re.I)
        if not m:
            return False
        out = fn(m)
        if out is None:
            return False
        lo, hi = out
        matched.append(m.group(0).strip())
        text = (text[: m.start()] + " " + text[m.end():]).strip()
        return True

    week_start = today - timedelta(days=today.weekday())
    rules = [
        (r"\b(?:on\s+)?(\d{4})-(\d{2})-(\d{2})\b",
         lambda m: (datetime(int(m[1]), int(m[2]), int(m[3]), tzinfo=tz), datetime(int(m[1]), int(m[2]), int(m[3]), tzinfo=tz) + timedelta(days=1))),
        (r"\b(?:today|earlier today|this morning)\b", lambda m: (today, today + timedelta(days=1))),
        (r"\byesterday\b", lambda m: (today - timedelta(days=1), today)),
        (r"\b(?:last|past|previous)\s+week\b", lambda m: (week_start - timedelta(days=7), week_start)),
        (r"\bthis\s+week\b", lambda m: (week_start, week_start + timedelta(days=7))),
        (r"\blast\s+month\b", lambda m: ((_month_start(today.year - (today.month == 1), (today.month - 2) % 12 + 1, tz)), _month_start(today.year, today.month, tz))),
        (r"\bthis\s+month\b", lambda m: (_month_start(today.year, today.month, tz), _next_month(_month_start(today.year, today.month, tz)))),
        (r"\blast\s+year\b", lambda m: (datetime(today.year - 1, 1, 1, tzinfo=tz), datetime(today.year, 1, 1, tzinfo=tz))),
        (r"\bthis\s+year\b", lambda m: (datetime(today.year, 1, 1, tzinfo=tz), datetime(today.year + 1, 1, 1, tzinfo=tz))),
        (r"\b(?:in\s+the\s+)?(?:last|past)\s+(\w+)\s+(day|week|month|year)s?\b",
         lambda m: (lambda n, u: None if n is None else (now - timedelta(days=n * {"day": 1, "week": 7, "month": 30, "year": 365}[u]), now))(_n(m[1]), m[2].lower())),
        (r"\b(\w+)\s+(day|week|month|year)s?\s+ago\b",
         lambda m: (lambda n, u: None if n is None else (today - timedelta(days=n * {"day": 1, "week": 7, "month": 30, "year": 365}[u] + (0 if u == "day" else 3)),
                                                         today - timedelta(days=max(n * {"day": 1, "week": 7, "month": 30, "year": 365}[u] - (0 if u == "day" else 3), 0)) + timedelta(days=1)))(_n(m[1]), m[2].lower())),
        (r"\b(?:in|during|from|on)?\s*\b(january|february|march|april|may|june|july|august|september|sept|october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|oct|nov|dec)\b(?:\s+(\d{4}))?(?!\s*\d{1,2}\b)",
         lambda m: (lambda mo, y: (_month_start(y, mo, tz), _next_month(_month_start(y, mo, tz))))(
             _MONTHS[m[1].lower()],
             int(m[2]) if m[2] else (today.year if _MONTHS[m[1].lower()] <= today.month else today.year - 1))),
        (r"\b(?:last|on|since)\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
         lambda m: (lambda d: (today - timedelta(days=d), today - timedelta(days=d) + timedelta(days=1)) if not m[0].lower().startswith("since")
                    else (today - timedelta(days=d), now))((today.weekday() - _DAYS[m[1].lower()]) % 7 or 7)),
    ]
    for pattern, fn in rules:
        if take(pattern, fn):
            break

    # "may" is also a verb: only keep a month match when it is clearly a date.
    if matched and matched[0].lower().strip() in {"may"}:
        text, lo, hi, matched = query.strip(), None, None, []

    text = re.sub(r"\s+", " ", text).strip(" ?.,!;:-")
    if matched:
        text = re.sub(r"\s+(?:from|in|on|during|since|at|of|for)$", "", text, flags=re.I).strip()
    text = re.sub(r"^(what|who|where|when|how)'s\b", r"\1 is", text, flags=re.I)
    stripped = _LEAD.sub("", text, count=1) if strip_scaffold else text
    stripped = _LEAD2.sub("", stripped, count=1) if strip_scaffold else stripped
    stripped = re.sub(r"\s+", " ", stripped).strip(" ?.,!;:-")
    # Keep the original if stripping left nothing useful.
    final = stripped if len(stripped) >= 2 else text or query.strip()
    return ParsedQuery(
        text=final,
        created_from=int(lo.timestamp()) if lo else None,
        created_to=int(hi.timestamp()) if hi else None,
        matched=matched,
    )
