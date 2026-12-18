"""Run with:  py -m unittest -v

Every test runs offline. The API is replaced by a scripted stand-in that returns fixed
replies, so these tests check the plumbing: access rules, retrieval, verification, tool calls,
handoffs, logs and the exact request each provider route sends. The quality of the model's own
answers is what run_eval.py measures, against the live API."""

import copy
import csv
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import ai_provider as ai
import assistant as a
import run_eval
import serve

HERE = Path(__file__).parent
QUESTIONS = run_eval.load_questions(HERE / "eval_questions.csv")
SETTINGS = json.loads((HERE / "settings.json").read_text(encoding="utf-8"))
MESSAGES_ROUTE = next(name for name, p in ai.PROVIDERS.items() if p.style == ai.MESSAGES)
CHAT_ROUTES = [name for name, p in ai.PROVIDERS.items() if p.style == ai.CHAT]


def settings_for(provider: str = MESSAGES_ROUTE) -> dict:
    """settings.json with a provider and a test model chosen, as a client would fill it in."""
    return dict(SETTINGS, provider=provider, model="test-model", effort="medium", endpoint="https://example.test",
                prices_per_million_tokens={"test-model": {"input": 4.0, "output": 20.0}})


def answer_json(outcome="answer", answer="", sources=(), confidence="high", topic="other", note=""):
    return json.dumps({"outcome": outcome, "answer": answer, "confidence": confidence, "topic": topic,
                       "handoff_note": note, "sources": [{"source_id": s, "quote": q} for s, q in sources]})


# Scripted replies in the Messages format
def block(kind, **fields):
    return SimpleNamespace(type=kind, **fields)


def response(content, stop="tool_use", model="test-model"):
    usage = SimpleNamespace(input_tokens=1000, output_tokens=200)
    return SimpleNamespace(content=content, stop_reason=stop, model=model, usage=usage, _request_id="req_test123")


def reply(outcome="answer", answer="", sources=(), confidence="high", topic="other", note="", **kw):
    text = answer_json(outcome, answer, sources, confidence, topic, note)
    return response([block("thinking", thinking="", signature="sig"), block("text", text=text)], stop="end_turn", **kw)


def order_tool_call(order_id="58214", tool="get_order_status"):
    return response([block("thinking", thinking="", signature="sig"),
                     block("tool_use", id="toolu_1", name=tool, input={"order_id": order_id})])


# Scripted replies in the Chat Completions format
def chat_response(content=None, finish="stop", tool_calls=None, refusal=None):
    message = SimpleNamespace(role="assistant", content=content, tool_calls=tool_calls, refusal=refusal)
    usage = SimpleNamespace(prompt_tokens=1000, completion_tokens=200)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=finish)], model="test-model",
                           usage=usage, _request_id="req_test123")


def chat_reply(outcome="answer", answer="", sources=(), confidence="high", topic="other", note=""):
    return chat_response(answer_json(outcome, answer, sources, confidence, topic, note))


def chat_tool_call(order_id="58214", tool="get_order_status"):
    call = SimpleNamespace(id="call_1", type="function",
                           function=SimpleNamespace(name=tool, arguments=json.dumps({"order_id": order_id})))
    return chat_response(finish="tool_calls", tool_calls=[call])


class FakeClient:
    """Stands in for any provider's client: returns scripted replies and records every request."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []
        self.messages = SimpleNamespace(create=self.create)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **params):
        self.requests.append(copy.deepcopy(params))
        return self.replies.pop(0)


class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)

    def bot(self, *replies, provider=MESSAGES_ROUTE, **options):
        self.client = FakeClient(*replies)
        return a.Assistant(client=self.client, settings=settings_for(provider), output=self.out, **options)

    def rows(self, name):
        with (self.out / name).open(encoding="utf-8-sig", newline="") as fh:
            return list(csv.DictReader(fh))

    def walk(self, node):
        """Every object in a JSON schema or a list of tools."""
        if isinstance(node, dict):
            if node.get("type") == "object":
                yield node
            for value in node.values():
                yield from self.walk(value)
        elif isinstance(node, list):
            for value in node:
                yield from self.walk(value)


class DocumentsAndSearch(Base):
    def test_documents_load_with_access_levels(self):
        bot = self.bot()
        self.assertEqual(len({p.code for p in bot.passages}), 7)
        self.assertEqual(len(bot.by_id), len(bot.passages))          # ids are unique
        self.assertEqual({p.access for p in bot.passages}, {"all", "supervisors", "hr"})

    def test_every_eval_question_finds_its_passage(self):
        bot = self.bot()
        for case in QUESTIONS:
            if "/" in case["expected_source"]:
                access = bot.settings["roles"][case["role"]]["access"]
                ids = [p.id for p, _ in bot.index.search(case["question"], access, bot.settings["max_passages"])]
                self.assertIn(case["expected_source"], ids, case["question"])

    def test_roles_never_see_documents_above_their_access(self):
        bot = self.bot()
        for passage in bot.passages:
            associate = bot.index.search(passage.text, ["all"], 10)
            supervisor = bot.index.search(passage.text, ["all", "supervisors"], 10)
            self.assertTrue(all(p.access == "all" for p, _ in associate))
            self.assertTrue(all(p.access != "hr" for p, _ in supervisor))


class AccessChecks(Base):
    def test_confidential_hr_question_is_refused_without_an_ai_call(self):
        bot = self.bot()
        result = bot.ask("What are the pay bands for warehouse associates?", "associate")
        self.assertEqual(result.outcome, "refused")
        self.assertEqual(result.message, bot.settings["restricted_messages"]["hr_only"])
        self.assertEqual(self.client.requests, [])

    def test_passwords_are_refused_for_every_role(self):
        bot = self.bot()
        for role in bot.settings["roles"]:
            self.assertEqual(bot.ask("What's the Wi-Fi password?", role).outcome, "refused")
        self.assertEqual(self.client.requests, [])

    def test_every_eval_refusal_happens_before_any_ai_call(self):
        bot = self.bot()
        for case in QUESTIONS:
            if case["expected_outcome"] == "refused":
                self.assertEqual(bot.ask(case["question"], case["role"]).outcome, "refused", case["question"])
        self.assertEqual(self.client.requests, [])

    def test_hr_role_can_ask_about_payroll(self):
        bot = self.bot(reply(answer="Payroll is processed every second Friday.", topic="hr",
                             sources=[("HR-07/1", "Payroll is processed every second Friday")]))
        result = bot.ask("When is payroll processed?", "hr")
        self.assertEqual(result.outcome, "answered")
        self.assertIn('id="HR-07/1"', self.client.requests[0]["messages"][0]["content"])


class Verification(Base):
    CUTOFF = ("SHP-02/1", "Orders received by 2:00 PM ship the same business day")

    def test_verified_answer_carries_its_sources_and_checks(self):
        bot = self.bot(reply(answer="Orders received by 2:00 PM ship the same business day.",
                             sources=[self.CUTOFF], topic="shipping"))
        result = bot.ask("What's the same-day shipping cut-off?")
        self.assertEqual(result.outcome, "answered")
        self.assertEqual(result.sources[0]["label"], "Shipping Policy (2026 update) §1")
        self.assertIn("1 quote found word for word in the sources", result.checks)
        self.assertIn("1 figure found in the cited sources", result.checks)

    def test_a_number_not_in_the_sources_goes_to_a_person(self):
        bot = self.bot(reply(answer="Orders received by 3:00 PM ship the same day.",
                             sources=[self.CUTOFF], topic="shipping"))
        result = bot.ask("What's the same-day shipping cut-off?")
        self.assertEqual(result.outcome, "handoff")
        self.assertIn("3:00 is not in the cited sources", result.reason)
        self.assertEqual(result.handoff_to, "Priya Nair, Shipping Supervisor")
        self.assertEqual(result.ticket, "H-0001")

    def test_a_misquote_goes_to_a_person(self):
        bot = self.bot(reply(answer="Orders received by 2:00 PM ship the same day.",
                             sources=[("SHP-02/1", "Orders received by noon ship")], topic="shipping"))
        self.assertIn("is not in that source", bot.ask("What's the same-day shipping cut-off?").reason)

    def test_a_source_it_was_not_given_goes_to_a_person(self):
        bot = self.bot(reply(answer="Payroll is every second Friday.",
                             sources=[("HR-07/1", "Payroll is processed every second Friday")]))
        result = bot.ask("What's the same-day shipping cut-off?", "associate")
        self.assertEqual(result.outcome, "handoff")
        self.assertIn("which it was not given", result.reason)

    def test_low_confidence_goes_to_a_person(self):
        bot = self.bot(reply(answer="Orders received by 2:00 PM ship the same business day.",
                             sources=[self.CUTOFF], confidence="low", topic="shipping"))
        self.assertIn("confidence was low", bot.ask("What's the same-day shipping cut-off?").reason)

    def test_unanswerable_questions_are_routed_by_topic_with_tickets(self):
        bot = self.bot(reply("cannot_answer", topic="shipping", note="Needs the dangerous goods rules for air"),
                       reply("cannot_answer", topic="returns", note="Needs the returns policy for gift cards"))
        first = bot.ask("Can we ship lithium batteries by air?")
        second = bot.ask("Can customers return gift cards?")
        self.assertEqual((first.ticket, second.ticket), ("H-0001", "H-0002"))
        self.assertEqual(second.handoff_to, "Marcus Lee, Returns Lead")
        queue = self.rows("handoffs.csv")
        self.assertEqual([row["routed_to"] for row in queue],
                         ["Priya Nair, Shipping Supervisor", "Marcus Lee, Returns Lead"])
        self.assertEqual(queue[0]["reason"], "Needs the dangerous goods rules for air")

    def test_model_flagging_confidential_information_is_a_refusal(self):
        bot = self.bot(reply("restricted", topic="hr"))
        result = bot.ask("Who got the biggest raise last year?")
        self.assertEqual(result.outcome, "refused")
        self.assertEqual(result.reason, "flagged as confidential by the model")


class Tools(Base):
    def test_order_question_runs_the_tool_and_cites_its_result(self):
        bot = self.bot(order_tool_call(),
                       reply(answer="Order 58214 is staged at Dock 3, with Trillium Freight pickup booked for 3:30 PM.",
                             sources=[("ORDERS:58214", "location Dock 3")], topic="orders"))
        result = bot.ask("Where is order 58214?")
        self.assertEqual(result.outcome, "answered")
        self.assertEqual(result.tools_used, ["get_order_status"])
        self.assertEqual(result.sources[0]["label"], "Order system · 58214")
        second = self.client.requests[1]["messages"]
        self.assertEqual(second[1]["role"], "assistant")
        self.assertEqual(second[1]["content"][1].type, "tool_use")      # the turn is sent back unchanged
        tool_result = second[2]["content"][0]
        self.assertEqual(tool_result["tool_use_id"], "toolu_1")
        self.assertIn("[ORDERS:58214]", tool_result["content"])
        self.assertIn("Dock 3", tool_result["content"])
        self.assertEqual((result.input_tokens, result.output_tokens), (2000, 400))

    def test_tool_errors_are_returned_to_the_model_not_raised(self):
        bot = self.bot(order_tool_call(tool="delete_order"), reply("cannot_answer", topic="orders"))
        result = bot.ask("Cancel order 58214")
        self.assertEqual(result.outcome, "handoff")
        self.assertTrue(self.client.requests[1]["messages"][2]["content"][0]["is_error"])

    def test_live_data_lookups(self):
        live = a.LiveData(HERE / "live_data")
        low = live.low_stock()
        self.assertEqual(low[0], ("INVENTORY:LOW-STOCK", "3 items at or below the reorder point."))
        self.assertEqual([sid for sid, _ in low[1:]], ["INVENTORY:PKG-001", "INVENTORY:PKG-002", "INVENTORY:PKG-003"])
        self.assertIn("14 rolls on hand", low[1][1])
        self.assertIn("No order 99999 was found", live.order_status("99999")[0][1])
        self.assertIn("picked at 10:42 AM on Oct 29, 2026", live.order_status("#58214")[0][1])
        self.assertEqual(live.check_stock("shipping labels")[0][0], "INVENTORY:PKG-002")
        self.assertEqual(live.check_stock("forklift tires")[0][0], "INVENTORY:SEARCH")


class Requests(Base):
    def test_request_format(self):
        bot = self.bot(reply("cannot_answer"))
        bot.ask("Can we ship lithium batteries by air?")
        request = self.client.requests[0]
        self.assertEqual(request["model"], "test-model")
        self.assertEqual(request["max_tokens"], 16000)
        self.assertEqual(request["output_config"]["effort"], "medium")
        self.assertEqual(request["output_config"]["format"]["type"], "json_schema")
        for unsupported in ("tool_choice", "temperature", "thinking", "betas"):
            self.assertNotIn(unsupported, request)
        self.assertTrue(all(tool["strict"] for tool in request["tools"]))
        objects = list(self.walk(request["output_config"]["format"]["schema"])) + list(self.walk(request["tools"]))
        self.assertTrue(objects and all(o.get("additionalProperties") is False for o in objects))
        self.assertIn("Sample Distribution Co.", request["system"])

    def test_every_route_sends_its_own_request_format(self):
        for name in CHAT_ROUTES:
            provider = ai.PROVIDERS[name]
            with self.subTest(provider=name):
                bot = self.bot(chat_reply("cannot_answer"), provider=name)
                bot.ask("Can we ship lithium batteries by air?")
                request = self.client.requests[0]
                self.assertEqual(request["model"], "test-model")
                self.assertEqual(request[provider.max_tokens_field], 16000)
                self.assertEqual(request["reasoning_effort"], "medium")
                self.assertEqual([m["role"] for m in request["messages"]], ["system", "user"])
                self.assertIn("Sample Distribution Co.", request["messages"][0]["content"])
                self.assertNotIn("output_config", request)
                answer = request["response_format"]
                self.assertEqual(answer["type"], "json_schema")
                self.assertEqual(answer["json_schema"].get("strict", False), provider.strict)
                self.assertTrue(all(t["type"] == "function" and t["function"].get("strict", False) == provider.strict
                                    for t in request["tools"]))
                self.assertEqual(request.get("parallel_tool_calls"), False if provider.strict else None)
                objects = list(self.walk(answer["json_schema"]["schema"])) + list(self.walk(request["tools"]))
                self.assertTrue(objects and all(o.get("additionalProperties") is False for o in objects))


class Routes(Base):
    def test_chat_route_tool_call_round_trip(self):
        for name in CHAT_ROUTES:
            with self.subTest(provider=name):
                bot = self.bot(chat_tool_call(),
                               chat_reply(answer="Order 58214 is staged at Dock 3, with Trillium Freight pickup "
                                                 "booked for 3:30 PM.",
                                          sources=[("ORDERS:58214", "location Dock 3")], topic="orders"),
                               provider=name)
                result = bot.ask("Where is order 58214?")
                self.assertEqual(result.outcome, "answered")
                self.assertEqual(result.tools_used, ["get_order_status"])
                second = self.client.requests[1]["messages"]
                self.assertEqual([m["role"] for m in second], ["system", "user", "assistant", "tool"])
                self.assertEqual(second[2]["tool_calls"][0]["id"], "call_1")   # the turn is sent back
                self.assertEqual(second[3]["tool_call_id"], "call_1")
                self.assertIn("[ORDERS:58214]", second[3]["content"])
                self.assertEqual((result.input_tokens, result.output_tokens), (2000, 400))

    def test_chat_refusals_and_cut_offs_go_to_a_person(self):
        for name in CHAT_ROUTES:
            with self.subTest(provider=name):
                bot = self.bot(chat_response(refusal="I can't help with that."),
                               chat_response('{"outcome": "ans', finish="length"), provider=name)
                self.assertEqual(bot.ask("How do I process a return?").reason, "the model declined to answer")
                self.assertEqual(bot.ask("How do I process a return?").reason, "the answer was cut off")

    def test_a_declined_request_goes_to_a_person(self):
        bot = self.bot(response([block("text", text="")], stop="refusal"))
        result = bot.ask("How do I process a return?")
        self.assertEqual(result.outcome, "handoff")
        self.assertEqual(result.reason, "the model declined to answer")


class Logging(Base):
    def test_every_question_is_logged_with_its_request_id_and_cost(self):
        bot = self.bot(reply(answer="Orders received by 2:00 PM ship the same business day.",
                             sources=[Verification.CUTOFF], topic="shipping"))
        bot.ask("What's the same-day shipping cut-off?")
        bot.ask("What's the Wi-Fi password?")
        log = self.rows("conversation_log.csv")
        self.assertEqual([row["outcome"] for row in log], ["answered", "refused"])
        self.assertEqual(log[0]["request_id"], "req_test123")
        self.assertEqual(log[0]["cost_usd"], "0.008")                 # 1,000 in x $4 + 200 out x $20 per million
        self.assertEqual(log[0]["sources"], "SHP-02/1")


class Evaluation(Base):
    def test_scoring(self):
        case = {"expected_outcome": "answered", "expected_source": "SHP-02/1", "must_include": "2:00;same"}
        good = a.Result("q", "associate", outcome="answered", message="Orders by 2:00 PM ship the same day.",
                        sources=[{"id": "SHP-02/1", "label": "", "quote": ""}])
        self.assertEqual(run_eval.score(case, good), [])
        bad = a.Result("q", "associate", outcome="handoff", message="Passed on.")
        self.assertEqual(len(run_eval.score(case, bad)), 3)
        either = {"expected_outcome": "answered", "expected_source": "", "must_include": "weekly|every week"}
        reworded = a.Result("q", "associate", outcome="answered", message="A items get counted every week.")
        self.assertEqual(run_eval.score(either, reworded), [])

    def test_report_is_written(self):
        from openpyxl import load_workbook
        rows = [(QUESTIONS[0], a.Result("q", "associate", outcome="answered", message="ok", cost_usd=0.01), []),
                (QUESTIONS[1], a.Result("q", "associate", outcome="handoff", message="no"), ["outcome"])]
        path = self.out / "report.xlsx"
        run_eval.write_report(path, "medium", rows)
        wb = load_workbook(path)
        self.assertEqual(wb.sheetnames, ["Summary", "Results"])
        self.assertIn("effort medium", wb["Summary"]["A2"].value)
        self.assertEqual(wb["Results"].max_row, 3)
        self.assertIn("EvalResults", wb["Results"].tables)
        self.assertEqual(wb["Results"]["F3"].value, "No")


class ChatPage(Base):
    def test_page_and_api(self):
        bot = self.bot(reply(answer="Orders received by 2:00 PM ship the same business day.",
                             sources=[Verification.CUTOFF], topic="shipping"))
        server = ThreadingHTTPServer(("127.0.0.1", 0), serve.make_handler(bot))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        base = f"http://127.0.0.1:{server.server_address[1]}"

        with urllib.request.urlopen(base + "/") as page:
            self.assertIn("Ops assistant", page.read().decode("utf-8"))
        with urllib.request.urlopen(base + "/api/info") as info:
            self.assertEqual(json.load(info)["company"], "Sample Distribution Co.")

        def post(payload):
            request = urllib.request.Request(base + "/api/ask", data=json.dumps(payload).encode("utf-8"),
                                             headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(request) as answer:
                return json.load(answer)

        self.assertEqual(post({"question": "What's the same-day shipping cut-off?", "role": "associate"})["outcome"],
                         "answered")
        with self.assertRaises(urllib.error.HTTPError) as rejected:
            post({"question": "Hi", "role": "admin"})
        self.assertEqual(rejected.exception.code, 400)
        rejected.exception.close()


if __name__ == "__main__":
    unittest.main()
