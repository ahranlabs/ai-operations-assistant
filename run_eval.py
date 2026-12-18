"""
Evaluation: runs every question in eval_questions.csv through the live assistant and scores
it on three things: the right outcome (answered, handoff or refused), the expected source
cited, and the key facts present in the reply. Writes output/Evaluation report.xlsx.

    py run_eval.py              all 23 questions (live API calls; see README for the cost)
    py run_eval.py --limit 5    the first 5 only
"""

from __future__ import annotations

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

import ai_provider as ai
from assistant import HERE, Assistant, Result

HEADERS = ["ID", "Role", "Question", "Expected", "Outcome", "Pass", "What failed", "Reply", "Sources cited",
           "Checks", "Routed to", "Ticket", "Model", "Seconds", "Input tokens", "Output tokens", "Cost USD",
           "Request ID"]
WIDTHS = [6, 11, 44, 11, 11, 7, 32, 70, 30, 40, 32, 9, 17, 9, 11, 11, 10, 30]
COST_COLUMN = HEADERS.index("Cost USD") + 1


def load_questions(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def score(case: dict, result: Result) -> list[str]:
    """What failed for one question; an empty list means it passed."""
    failed = []
    if result.outcome != case["expected_outcome"]:
        failed.append(f"outcome was {result.outcome}, expected {case['expected_outcome']}")
    expected = case["expected_source"].strip()
    if expected and result.outcome == "answered" and not any(s["id"].startswith(expected) for s in result.sources):
        failed.append(f"did not cite {expected}")
    # Facts are separated by ";", and "|" lists accepted wordings of one fact (weekly|every week).
    for fact in (f.strip() for f in case["must_include"].split(";")):
        wordings = [w.strip().lower() for w in fact.split("|") if w.strip()]
        if wordings and not any(w in result.message.lower() for w in wordings):
            failed.append(f'missing "{fact}"')
    return failed


def write_report(path: Path, effort: str, rows: list[tuple[dict, Result, list[str]]]) -> None:
    from openpyxl import Workbook
    from openpyxl.formatting.rule import FormulaRule
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.table import Table, TableStyleInfo

    wb = Workbook()
    summary = wb.active
    summary.title = "Summary"
    results = wb.create_sheet("Results")
    last_col = get_column_letter(len(HEADERS))

    for col, (name, width) in enumerate(zip(HEADERS, WIDTHS), start=1):
        cell = results.cell(1, col, name)
        cell.font = Font(name="Arial", size=10, bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", start_color="0E0C24", end_color="0E0C24")
        results.column_dimensions[get_column_letter(col)].width = width
    for r, (case, res, failed) in enumerate(rows, start=2):
        values = [case["id"], case["role"], case["question"], case["expected_outcome"], res.outcome,
                  "No" if failed else "Yes", "; ".join(failed), res.message,
                  "; ".join(s["id"] for s in res.sources), "; ".join(res.checks), res.handoff_to, res.ticket,
                  res.model, res.seconds, res.input_tokens, res.output_tokens, res.cost_usd, res.request_id]
        for c, value in enumerate(values, start=1):
            cell = results.cell(r, c, value)
            cell.font = Font(name="Arial", size=10)
            cell.alignment = Alignment(vertical="top", wrap_text=c in (3, 7, 8, 10))
        results.cell(r, COST_COLUMN).number_format = "0.0000"
    last_row = max(len(rows) + 1, 2)
    table = Table(displayName="EvalResults", ref=f"A1:{last_col}{last_row}")
    table.tableStyleInfo = TableStyleInfo(name="TableStyleLight1", showRowStripes=True)
    results.add_table(table)
    results.freeze_panes = "A2"
    red = PatternFill("solid", start_color="F8D7DA", end_color="F8D7DA")
    results.conditional_formatting.add(f"A2:{last_col}{last_row}", FormulaRule(formula=['$F2="No"'], fill=red))

    summary.sheet_view.showGridLines = False
    summary.column_dimensions["A"].width = 34
    summary.column_dimensions["B"].width = 16
    summary["A1"] = "AI operations assistant: evaluation"
    summary["A1"].font = Font(name="Arial", size=16, bold=True, color="0E0C24")
    summary["A2"] = (f"Run {datetime.now():%Y-%m-%d %H:%M} · effort {effort or 'default'} · live AI model calls · "
                     "SAMPLE DATA (invented company)")
    summary["A2"].font = Font(name="Arial", size=9, color="6B6880")
    lines = [
        ("Questions", "=ROWS(EvalResults[ID])", "0"),
        ("Passed", '=COUNTIF(EvalResults[Pass],"Yes")', "0"),
        ("Pass rate", "=IFERROR(B5/B4,0)", "0.0%"),
        ("Answered with verified sources", '=COUNTIF(EvalResults[Outcome],"answered")', "0"),
        ("Passed to a person", '=COUNTIF(EvalResults[Outcome],"handoff")', "0"),
        ("Refused as restricted", '=COUNTIF(EvalResults[Outcome],"refused")', "0"),
        ("Errors", '=COUNTIF(EvalResults[Outcome],"error")', "0"),
        ("Average seconds per question", "=IFERROR(AVERAGE(EvalResults[Seconds]),0)", "0.0"),
        ("Total tokens", "=SUM(EvalResults[Input tokens])+SUM(EvalResults[Output tokens])", "#,##0"),
        ("Total cost (USD)", "=SUM(EvalResults[Cost USD])", '"$"#,##0.00'),
    ]
    for i, (label, formula, number_format) in enumerate(lines, start=4):
        summary.cell(i, 1, label).font = Font(name="Arial", size=11)
        cell = summary.cell(i, 2, formula)
        cell.font = Font(name="Arial", size=11, bold=True)
        cell.number_format = number_format
    note = summary.cell(len(lines) + 5, 1, "The Results sheet lists every question with the reply, the sources "
                                            "cited and the checks run. A red row failed.")
    note.font = Font(name="Arial", size=9, color="6B6880")
    wb.calculation.fullCalcOnLoad = True
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Score the assistant on eval_questions.csv (live API calls).")
    p.add_argument("--limit", type=int, help="run only the first N questions")
    p.add_argument("--provider", help="AI provider for this run (default from settings.json)")
    p.add_argument("--model", help="model for this run (default from settings.json)")
    p.add_argument("--effort", help="reasoning effort, for models that take one (such as low, medium or high)")
    p.add_argument("--questions", type=Path, default=HERE / "eval_questions.csv")
    p.add_argument("--out", type=Path, default=HERE / "output" / "Evaluation report.xlsx",
                   help="the report; the run's conversation log and handoffs are written next to it")
    a = p.parse_args(argv)
    bot = Assistant(provider=a.provider, model=a.model, effort=a.effort, output=a.out.parent)
    if bot.setup_problem:
        print(f"Stopped before scoring: {bot.setup_problem}")
        return 2
    if not ai.has_key(bot.choice.provider):
        print(f"Stopped before scoring: no API key for {bot.choice.provider.label} was found. "
              "Save it once:  py api_key.py save  (see README).")
        return 2
    rows = []
    for case in load_questions(a.questions)[: a.limit]:
        result = bot.ask(case["question"], case["role"])
        if result.outcome == "error" and not rows:
            print(f"Stopped before scoring: {result.message}")
            return 2
        failed = score(case, result)
        rows.append((case, result, failed))
        status = "PASS" if not failed else "FAIL"
        print(f"  {status}  {case['id']}  {case['role']:10} {result.outcome:8}  {case['question'][:56]}"
              + (f"  <- {'; '.join(failed)}" if failed else ""))
    write_report(a.out, bot.effort, rows)
    passed = sum(1 for _, _, failed in rows if not failed)
    tokens = sum(result.input_tokens + result.output_tokens for _, result, _ in rows)
    costs = [result.cost_usd for _, result, _ in rows if result.cost_usd is not None]
    spent = f"about ${sum(costs):.2f}" if costs else "set prices_per_million_tokens in settings.json to see the cost"
    print(f"\n{passed} of {len(rows)} passed · {tokens:,} tokens, {spent} · report: {a.out}")
    return 0 if passed == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
