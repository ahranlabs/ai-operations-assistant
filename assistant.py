"""
AI operations assistant: answers warehouse staff questions from company documents
and live order and stock data, using an AI model.

Every question goes through six steps:
  1. Question      asked in plain English, at the command line or on the local chat page
  2. Access check  the role decides which documents may be used; confidential HR topics
                   and passwords are refused before any AI call
  3. Retrieve      the most relevant document sections are found (BM25 search), only
                   from documents that role may see
  4. Draft         the model answers from those sections and from live order and stock tools,
                   and returns JSON with a quote for every source it used
  5. Verify        Python checks each quote word for word against its source, checks that
                   every number in the answer appears in a cited source, and checks confidence
  6. Respond       a verified answer with its sources, or a handoff to the named person
                   for that topic, with a ticket number and what was found

    py assistant.py --role associate
    py assistant.py --ask "How do I process a return?"

Needs an AI provider and model in settings.json (py ai_provider.py lists the choices) and its
API key, saved once with  py api_key.py save  (see README). Every answer is a live API call.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import ai_provider as ai

HERE = Path(__file__).parent
MAX_TOOL_ROUNDS = 4
MAX_QUESTION_CHARS = 500
CONFIDENCE_RANK = {"low": 0, "medium": 1, "high": 2}
TOPICS = ["returns", "shipping", "orders", "purchasing", "inventory", "safety", "scheduling", "hr", "other"]

SYSTEM_PROMPT = """You are the operations assistant for {company}, a distribution centre. Warehouse staff ask you about procedures, orders and stock.

Answer only from the company passages in the message and from your tools' results. Each passage has an id, and each line of a tool result starts with its source ID in square brackets.

- Use the tools for order status and stock levels; the documents hold no live data.
- List every source you rely on in "sources", with its ID and a short phrase copied exactly from it.
- Use only numbers, times, names and amounts that appear in your sources. Don't calculate new figures.
- If the sources don't answer the question, set outcome to "cannot_answer", leave sources empty and say in handoff_note what the person needs. Never guess.
- If the question asks for someone's personal details, pay or other confidential HR information that the passages don't give, set outcome to "restricted".
- Write the answer in plain English, one to three short sentences, for someone on the warehouse floor.
- Set topic to the area the question belongs to; it decides who receives a handoff.
- Set confidence to how fully your sources support the answer."""

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "outcome": {"type": "string", "enum": ["answer", "cannot_answer", "restricted"]},
        "answer": {"type": "string"},
        "sources": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"source_id": {"type": "string"}, "quote": {"type": "string"}},
                "required": ["source_id", "quote"],
                "additionalProperties": False,
            },
        },
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
        "topic": {"type": "string", "enum": TOPICS},
        "handoff_note": {"type": "string"},
    },
    "required": ["outcome", "answer", "sources", "confidence", "topic", "handoff_note"],
    "additionalProperties": False,
}

# The tools, in one provider-neutral form; ai_provider.py turns them into each provider's format.
TOOLS = [
    {
        "name": "get_order_status",
        "description": "Look up one customer order in the order system by its order number. "
                       "Returns its status, location, pick time and carrier pickup.",
        "parameters":{
            "type": "object",
            "properties": {"order_id": {"type": "string", "description": "The order number, for example 58214"}},
            "required": ["order_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "check_stock",
        "description": "Look up on-hand stock of a supply or stocked item by name or SKU, "
                       "with its reorder point and location.",
        "parameters":{
            "type": "object",
            "properties": {"item": {"type": "string", "description": "Item name or SKU, for example pallet wrap"}},
            "required": ["item"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_low_stock",
        "description": "List every item whose on-hand stock is at or below its reorder point.",
        "parameters":{"type": "object", "properties": {}, "required": [], "additionalProperties": False},
    },
]


class AssistantError(Exception):
    """A problem that stops an answer, explained in plain words (no API key, network, ...)."""


# ------------------------------------------------------------------ documents and search

@dataclass
class Passage:
    id: str          # e.g. RET-01/3
    code: str        # e.g. RET-01
    doc_title: str
    section: str     # e.g. 3. Processing a return
    access: str      # all | supervisors | hr
    text: str

    @property
    def label(self) -> str:
        return f"{self.doc_title} §{self.id.split('/', 1)[1]}"


def split_front_matter(raw: str, name: str) -> tuple[dict[str, str], str]:
    match = re.match(r"---\n(.*?)\n---\n(.*)", raw.replace("\r\n", "\n"), re.S)
    if not match:
        raise ValueError(f"{name}: no front matter")
    meta = dict(line.split(":", 1) for line in match.group(1).splitlines() if ":" in line)
    return {k.strip(): v.strip() for k, v in meta.items()}, match.group(2)


def load_documents(folder: Path) -> list[Passage]:
    """One passage per "## " section of every Markdown document."""
    passages = []
    for path in sorted(folder.glob("*.md")):
        meta, body = split_front_matter(path.read_text(encoding="utf-8"), path.name)
        for n, section in enumerate(re.split(r"(?m)^## +", body)[1:], start=1):
            heading, _, text = section.partition("\n")
            number = re.match(r"\d+", heading)
            passages.append(Passage(
                id=f"{meta['code']}/{number.group() if number else n}", code=meta["code"],
                doc_title=meta["title"], section=heading.strip(), access=meta.get("access", "all"),
                text=" ".join(text.split())))
    return passages


STOPWORDS = set("""a an and any are as at be by can could do does for from have how i if in is it
me my of on or our should that the their there this to was we what when where which who why will
with would you your""".split())
SYNONYMS = {"po": "purchase order", "pos": "purchase orders", "rma": "return authorization",
            "ppe": "personal protective equipment", "ot": "overtime", "cutoff": "cut off",
            "payday": "payroll", "hivis": "high visibility"}


def stem(word: str) -> str:
    """A small suffix stripper, so 'returns', 'returned' and 'return' match."""
    for suffix, replacement in (("ies", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3 and not word.endswith("ss"):
            word = word[: len(word) - len(suffix)] + replacement
            if suffix in ("ing", "ed") and word[-1] == word[-2] and word[-1] not in "lsz":
                word = word[:-1]          # shipped -> ship
            break
    if len(word) > 4 and word.endswith("e"):
        word = word[:-1]                  # approve and approves -> approv
    return word


def tokenize(text: str, expand: bool = False) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    if expand:
        words = [w for word in words for w in SYNONYMS.get(word, word).split()]
    return [stem(w) for w in words if w not in STOPWORDS]


class SearchIndex:
    """BM25 ranking over document sections."""

    def __init__(self, passages: list[Passage], k1: float = 1.5, b: float = 0.75):
        self.passages, self.k1, self.b = passages, k1, b
        self.docs = [tokenize(f"{p.doc_title} {p.section} {p.text}") for p in passages]
        self.avg_len = sum(map(len, self.docs)) / max(len(self.docs), 1)
        counts: dict[str, int] = {}
        for tokens in self.docs:
            for token in set(tokens):
                counts[token] = counts.get(token, 0) + 1
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in counts.items()}

    def search(self, query: str, access: list[str], limit: int) -> list[tuple[Passage, float]]:
        terms = set(tokenize(query, expand=True))
        scored = []
        for passage, tokens in zip(self.passages, self.docs):
            if passage.access not in access:
                continue                  # a role never sees documents above its access
            score = 0.0
            for term in terms:
                tf = tokens.count(term)
                if tf:
                    norm = self.k1 * (1 - self.b + self.b * len(tokens) / self.avg_len)
                    score += self.idf[term] * tf * (self.k1 + 1) / (tf + norm)
            if score > 0:
                scored.append((passage, score))
        scored.sort(key=lambda pair: -pair[1])
        return scored[:limit]


# ------------------------------------------------------------------ live order and stock data

def clock(stamp: str) -> str:
    """'2026-10-29 10:42' -> '10:42 AM on Oct 29, 2026'."""
    d = datetime.strptime(stamp, "%Y-%m-%d %H:%M")
    return f"{d.hour % 12 or 12}:{d.minute:02d} {'AM' if d.hour < 12 else 'PM'} on {d:%b} {d.day}, {d.year}"


def describe_order(row: dict) -> str:
    parts = [f"Order {row['order_id']} for {row['customer']}: status {row['status']}", f"{row['lines']} lines"]
    if row["picked_at"]:
        parts.append(f"picked at {clock(row['picked_at'])}")
    parts.append(f"location {row['location']}")
    if row["pickup_at"]:
        parts.append(f"{row['carrier']} pickup booked for {clock(row['pickup_at'])}")
    elif row["carrier"]:
        parts.append(f"carrier {row['carrier']}")
    if row["note"]:
        parts.append(row["note"])
    return "; ".join(parts) + "."


def describe_stock(row: dict) -> str:
    low = int(row["on_hand"]) <= int(row["reorder_point"])
    return (f"{row['item']} ({row['sku']}): {row['on_hand']} {row['unit']} on hand; reorder point "
            f"{row['reorder_point']}; location {row['location']}" + ("; at or below the reorder point" if low else "") + ".")


class LiveData:
    """Order and stock lookups. The exports are read on every call, so edits show at once."""

    def __init__(self, folder: Path):
        self.folder = folder

    def _rows(self, name: str) -> list[dict]:
        with (self.folder / name).open(encoding="utf-8-sig", newline="") as fh:
            return list(csv.DictReader(fh))

    def order_status(self, order_id: str) -> list[tuple[str, str]]:
        digits = re.sub(r"\D", "", order_id)[:12]
        for row in self._rows("orders.csv"):
            if digits and row["order_id"] == digits:
                return [(f"ORDERS:{digits}", describe_order(row))]
        return [(f"ORDERS:{digits or 'UNKNOWN'}", f"No order {digits or order_id[:20]} was found in the order system.")]

    def check_stock(self, item: str) -> list[tuple[str, str]]:
        words = tokenize(item)
        hits = []
        for row in self._rows("inventory.csv"):
            name = tokenize(f"{row['item']} {row['sku']}")
            if words and all(any(n.startswith(w) for n in name) for w in words):
                hits.append((f"INVENTORY:{row['sku']}", describe_stock(row)))
        return hits or [("INVENTORY:SEARCH", f'No stocked item matches "{item[:60]}".')]

    def low_stock(self) -> list[tuple[str, str]]:
        low = [r for r in self._rows("inventory.csv") if int(r["on_hand"]) <= int(r["reorder_point"])]
        summary = f"{len(low)} item{'' if len(low) == 1 else 's'} at or below the reorder point."
        return [("INVENTORY:LOW-STOCK", summary)] + [(f"INVENTORY:{r['sku']}", describe_stock(r)) for r in low]


# ------------------------------------------------------------------ verification

QUOTE_MAP = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"',
                           "–": "-", "—": "-", " ": " "})
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?(?::\d\d)?")


def normalize(text: str) -> str:
    return " ".join(text.translate(QUOTE_MAP).lower().split()).strip(" .,;:")


def numbers_in(text: str) -> set[str]:
    found = set()
    for match in NUMBER.finditer(text):
        token = match.group().replace(",", "")
        found.add(token)
        found.update(token.split(":"))   # "2:00" also allows "2"
    return found


def verify(reply: dict, seen: dict[str, str], question: str, min_confidence: str) -> tuple[bool, list[str], str]:
    """Check an answer against the sources the model was given. Returns (passed, checks, why it failed)."""
    sources = reply.get("sources") or []
    if not sources:
        return False, [], "it cited no source"
    cited = []
    for source in sources:
        sid, quote = str(source.get("source_id", "")).strip(), normalize(str(source.get("quote", "")))
        if sid not in seen:
            return False, [], f"it cited {sid or 'a blank source'}, which it was not given"
        if not quote or quote not in normalize(seen[sid]):
            return False, [], f"the quote from {sid} is not in that source"
        cited.append(seen[sid])
    allowed = numbers_in(" ".join(cited) + " " + question)
    figures = [m.group().replace(",", "") for m in NUMBER.finditer(reply.get("answer", ""))]
    for figure in figures:
        if figure not in allowed and not (":" in figure and all(p in allowed for p in figure.split(":"))):
            return False, [], f"{figure} is not in the cited sources"
    confidence = str(reply.get("confidence", ""))
    if CONFIDENCE_RANK.get(confidence, -1) < CONFIDENCE_RANK[min_confidence]:
        return False, [], f"confidence was {confidence or 'missing'}"
    checks = [f"{len(sources)} quote{'' if len(sources) == 1 else 's'} found word for word in the sources"]
    if figures:
        checks.append(f"{len(figures)} figure{'' if len(figures) == 1 else 's'} found in the cited sources")
    checks.append(f"confidence {confidence}")
    return True, checks, ""


# ------------------------------------------------------------------ the model's answer

def parse_reply(text: str) -> dict | None:
    try:
        reply = json.loads(text)
    except (TypeError, ValueError):
        return None
    if not isinstance(reply, dict) or reply.get("outcome") not in {"answer", "cannot_answer", "restricted"}:
        return None
    return reply


def cost(prices: dict, models: tuple[str, ...], input_tokens: int, output_tokens: int) -> float | None:
    """USD from the prices per million tokens in settings.json, found by the model chosen and then by
    the model the provider reported; None when no price is set."""
    price = next((prices[m] for m in models if m in prices), None)
    if not price or not (input_tokens or output_tokens):
        return None
    try:
        return round((input_tokens * float(price["input"]) + output_tokens * float(price["output"])) / 1_000_000, 4)
    except (KeyError, TypeError, ValueError):
        return None


def phrase_pattern(phrases: list[str]) -> re.Pattern:
    alternatives = (r"\s+".join(map(re.escape, p.split())) for p in phrases)
    return re.compile(r"\b(" + "|".join(alternatives) + r")\b", re.I)


# ------------------------------------------------------------------ records

def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@dataclass
class Result:
    question: str
    role: str
    outcome: str = ""                 # answered | handoff | refused | error
    message: str = ""
    sources: list[dict] = field(default_factory=list)
    checks: list[str] = field(default_factory=list)
    topic: str = ""
    handoff_to: str = ""
    ticket: str = ""
    reason: str = ""
    model: str = ""
    tools_used: list[str] = field(default_factory=list)
    passages: list[str] = field(default_factory=list)
    seconds: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None
    request_id: str = ""


class Records:
    """The conversation log and the handoff queue, as CSV files, safe to use from several threads."""

    LOG_FIELDS = ["time", "role", "question", "outcome", "message", "sources", "checks", "topic",
                  "handoff_to", "ticket", "reason", "model", "tools_used",
                  "seconds", "input_tokens", "output_tokens", "cost_usd", "request_id"]
    HANDOFF_FIELDS = ["ticket", "time", "role", "question", "topic", "routed_to", "reason",
                      "passages_found", "tools_used"]

    def __init__(self, folder: Path):
        self.folder = folder
        self.lock = threading.Lock()

    def add_handoff(self, result: Result) -> str:
        with self.lock:
            path = self.folder / "handoffs.csv"
            last = 0
            if path.exists():
                with path.open(encoding="utf-8-sig", newline="") as fh:
                    for row in csv.DictReader(fh):
                        last = max(last, int(re.sub(r"\D", "", row.get("ticket") or "") or 0))
            ticket = f"H-{last + 1:04d}"
            self._append(path, self.HANDOFF_FIELDS, {
                "ticket": ticket, "time": now(), "role": result.role, "question": result.question,
                "topic": result.topic, "routed_to": result.handoff_to, "reason": result.reason,
                "passages_found": "; ".join(result.passages), "tools_used": "; ".join(result.tools_used)})
            return ticket

    def log(self, result: Result) -> None:
        with self.lock:
            self._append(self.folder / "conversation_log.csv", self.LOG_FIELDS, {
                "time": now(), "role": result.role, "question": result.question, "outcome": result.outcome,
                "message": result.message, "sources": "; ".join(s["id"] for s in result.sources),
                "checks": "; ".join(result.checks), "topic": result.topic, "handoff_to": result.handoff_to,
                "ticket": result.ticket, "reason": result.reason, "model": result.model,
                "tools_used": "; ".join(result.tools_used),
                "seconds": result.seconds, "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
                "cost_usd": "" if result.cost_usd is None else result.cost_usd, "request_id": result.request_id})

    def _append(self, path: Path, fields: list[str], row: dict) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        new = not path.exists()
        # A BOM on a new file lets Excel read it as UTF-8; appends must not add another.
        with path.open("a", encoding="utf-8-sig" if new else "utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            if new:
                writer.writeheader()
            writer.writerow(row)


# ------------------------------------------------------------------ the assistant

class Assistant:
    def __init__(self, client=None, provider: str | None = None, model: str | None = None,
                 effort: str | None = None, settings: Path | dict = HERE / "settings.json",
                 docs: Path = HERE / "company_docs", data: Path = HERE / "live_data", output: Path = HERE / "output"):
        self.settings = settings if isinstance(settings, dict) else json.loads(Path(settings).read_text(encoding="utf-8"))
        try:
            self.choice, self.setup_problem = ai.choose(self.settings, provider, model, effort), ""
        except ai.ProviderError as exc:   # questions refused before any AI call still work
            self.choice, self.setup_problem = None, str(exc)
        self.model = self.choice.model if self.choice else ""
        self.effort = self.choice.effort if self.choice else ""
        self.prices = self.settings.get("prices_per_million_tokens") or {}
        self.passages = load_documents(Path(docs))
        self.by_id = {p.id: p for p in self.passages}
        self.index = SearchIndex(self.passages)
        self.live = LiveData(Path(data))
        self.records = Records(Path(output))
        self.system = SYSTEM_PROMPT.format(company=self.settings["company"])
        self.never = phrase_pattern(self.settings["restricted"]["never"])
        self.hr_only = phrase_pattern(self.settings["restricted"]["hr_only"])
        self._client = client

    @property
    def client(self):
        if self._client is None:
            if self.choice is None:
                raise AssistantError(self.setup_problem)
            self._client = ai.connect(self.choice)
        return self._client

    def ask(self, question: str, role: str = "associate") -> Result:
        if role not in self.settings["roles"]:
            raise ValueError(f"unknown role {role!r}")
        started = time.perf_counter()
        result = Result(question=" ".join(question.split())[:MAX_QUESTION_CHARS], role=role)
        if not result.question:
            result.outcome, result.message = "error", "Type a question first."
            return result
        try:
            self._answer(result)
        except (AssistantError, ai.ProviderError) as exc:
            result.outcome, result.message, result.reason = "error", str(exc), "technical problem"
        result.seconds = round(time.perf_counter() - started, 2)
        result.cost_usd = cost(self.prices, (self.model, result.model), result.input_tokens, result.output_tokens)
        self.records.log(result)
        return result

    # Steps 2 to 6 for one question.
    def _answer(self, result: Result) -> Result:
        restricted = self.access_check(result.question, result.role)
        if restricted:
            return self.refuse(result, restricted, "refused before any AI call")

        hits = self.index.search(result.question, self.settings["roles"][result.role]["access"],
                                 self.settings.get("max_passages", 4))
        result.passages = [p.id for p, _ in hits]
        seen = {p.id: f"{p.doc_title}. {p.section}. {p.text}" for p, _ in hits}

        if self.choice is None:
            raise AssistantError(self.setup_problem)
        chat = ai.Conversation(self.choice, self.client, self.system, tools=TOOLS, schema=ANSWER_SCHEMA,
                               max_tokens=16000)
        chat.add_user(self.prompt(result.question, result.role, hits))
        for _ in range(MAX_TOOL_ROUNDS + 1):
            turn = chat.send()
            result.model = turn.model
            result.request_id = turn.request_id or result.request_id
            result.input_tokens += turn.input_tokens
            result.output_tokens += turn.output_tokens
            if turn.stop == "refusal":
                return self.hand_off(result, "other", "the model declined to answer")
            if turn.stop != "tool_calls":
                break
            if not turn.tool_calls:
                return self.hand_off(result, "other", "a tool call came back without its details")
            chat.add_tool_results(turn, self.tool_results(turn.tool_calls, seen, result))
        else:
            return self.hand_off(result, "other", "too many tool calls without an answer")

        if turn.stop == "max_tokens":
            return self.hand_off(result, "other", "the answer was cut off")
        reply = parse_reply(turn.text)
        if reply is None:
            return self.hand_off(result, "other", "the answer could not be read")
        topic = reply.get("topic") if reply.get("topic") in TOPICS else "other"
        if reply["outcome"] == "restricted":
            return self.refuse(result, "hr_only", "flagged as confidential by the model")
        if reply["outcome"] == "cannot_answer":
            return self.hand_off(result, topic, reply.get("handoff_note") or "not covered by the documents or live data")
        passed, checks, why = verify(reply, seen, result.question, self.settings.get("min_confidence", "medium"))
        if not passed:
            return self.hand_off(result, topic, f"the answer failed verification: {why}")
        result.outcome, result.topic, result.checks = "answered", topic, checks
        result.message = str(reply.get("answer", "")).strip()
        result.sources = [self.describe_source(s) for s in reply["sources"]]
        return result

    def access_check(self, question: str, role: str) -> str | None:
        if self.never.search(question):
            return "never"
        if "hr" not in self.settings["roles"][role]["access"] and self.hr_only.search(question):
            return "hr_only"
        return None

    def prompt(self, question: str, role: str, hits: list[tuple[Passage, float]]) -> str:
        lines = [f"Asked by: {self.settings['roles'][role]['label']}", f"Question: {question}", ""]
        if hits:
            lines.append("Company passages (the only documents you may use):")
            for p, _ in hits:
                lines += [f'<passage id="{p.id}" title="{p.doc_title}, section {p.section}">', p.text, "</passage>"]
        else:
            lines.append("Company passages: none matched this question.")
        return "\n".join(lines)

    def run_tool(self, name: str, args: dict) -> list[tuple[str, str]]:
        if name == "get_order_status":
            return self.live.order_status(str(args.get("order_id", "")))
        if name == "check_stock":
            return self.live.check_stock(str(args.get("item", ""))[:80])
        if name == "list_low_stock":
            return self.live.low_stock()
        raise KeyError(f"unknown tool {name}")

    def tool_results(self, calls: list[ai.ToolCall], seen: dict[str, str],
                     result: Result) -> list[tuple[ai.ToolCall, str, bool]]:
        """What each tool returned, each line led by its source ID: (call, text, True if it failed)."""
        results = []
        for call in calls:
            result.tools_used.append(call.name)
            try:
                records = self.run_tool(call.name, call.arguments)
            except (KeyError, ValueError, OSError) as exc:
                results.append((call, f"Tool error: {exc}", True))
                continue
            seen.update(records)
            results.append((call, "\n".join(f"[{sid}] {text}" for sid, text in records), False))
        return results

    def describe_source(self, source: dict) -> dict:
        sid = str(source["source_id"]).strip()
        passage = self.by_id.get(sid)
        if passage:
            label = passage.label
        else:
            system, _, key = sid.partition(":")
            label = f"{'Order system' if system == 'ORDERS' else 'Inventory system'} · {key}"
        return {"id": sid, "label": label, "quote": str(source["quote"]).strip()}

    def hand_off(self, result: Result, topic: str, reason: str) -> Result:
        routes = self.settings["handoff_routes"]
        result.outcome, result.topic, result.reason = "handoff", topic, reason
        result.handoff_to = routes.get(topic) or routes["other"]
        result.ticket = self.records.add_handoff(result)
        result.message = (f"I couldn't confirm this from company documents or live data, so I've sent your question "
                          f"and what I found to {result.handoff_to}. Ticket {result.ticket}.")
        return result

    def refuse(self, result: Result, kind: str, reason: str) -> Result:
        result.outcome, result.topic, result.reason = "refused", "hr" if kind == "hr_only" else "other", reason
        result.message = self.settings["restricted_messages"][kind]
        return result


# ------------------------------------------------------------------ command line

LABELS = {"answered": "ANSWER", "handoff": "HANDOFF", "refused": "RESTRICTED", "error": "ERROR"}


def print_result(r: Result) -> None:
    print(f"\n{LABELS[r.outcome]}: {r.message}")
    for s in r.sources:
        print(f'  Source: {s["label"]}: "{s["quote"]}"')
    if r.checks:
        print("  Checks: " + " · ".join(r.checks))
    if r.outcome in ("handoff", "refused"):
        print(f"  Reason: {r.reason}")
    meta = ([] if r.model else ["no AI call"]) + [f"{r.seconds:.1f} s"]
    if r.input_tokens:
        meta.append(f"{r.input_tokens + r.output_tokens:,} tokens")
    if r.request_id:
        meta.append(r.request_id)
    print("  " + " · ".join(meta))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Ask the operations assistant (live API calls).")
    p.add_argument("--role", default="associate", help="associate, supervisor or hr")
    p.add_argument("--ask", help="ask one question and exit")
    p.add_argument("--provider", help="AI provider for this run (default from settings.json)")
    p.add_argument("--model", help="model for this run (default from settings.json)")
    p.add_argument("--effort", help="reasoning effort, for models that take one (such as low, medium or high)")
    a = p.parse_args(argv)
    bot = Assistant(provider=a.provider, model=a.model, effort=a.effort)
    role = a.role
    if role not in bot.settings["roles"]:
        p.error(f"--role must be one of: {', '.join(bot.settings['roles'])}")
    if bot.setup_problem:
        print(f"Note: {bot.setup_problem} Until then only questions refused before any AI call get an answer.")
    if a.ask:
        result = bot.ask(a.ask, role)
        print_result(result)
        return 1 if result.outcome == "error" else 0
    print(f"Operations assistant for {bot.settings['company']}, asking as {role}.")
    print("Type a question, /role supervisor to switch roles, or quit.")
    while True:
        try:
            question = input("\nAsk> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if question.lower() in {"quit", "exit", "q"}:
            return 0
        if question.startswith("/role"):
            wanted = question[5:].strip()
            if wanted in bot.settings["roles"]:
                role = wanted
                print(f"Now asking as {role}.")
            else:
                print(f"Roles: {', '.join(bot.settings['roles'])}")
            continue
        if question:
            print_result(bot.ask(question, role))


if __name__ == "__main__":
    sys.exit(main())
