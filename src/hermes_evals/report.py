"""Summarize a graded run: terminal text, a self-contained report.html, and a failure-tag sheet."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict
from importlib.resources import files
from pathlib import Path

from .hermes import describe
from .models import HarnessError, RunScore, Trajectory
from .runner import load_run
from .stats import PassRate, pass_rate, sign_test

REPORT_FILE, TAGS_FILE = "report.html", "failure_tags.csv"
CAUSES = ("model", "prompt", "grader", "retrieval")


def _rate(scores: list[RunScore]) -> PassRate:
    by_case: dict[str, list[bool]] = defaultdict(list)
    for rs in scores:
        by_case[rs.case_id].append(bool(rs.passed))
    return pass_rate(by_case)


def _clean(value):
    """NaN is not valid JSON; send null instead."""
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clean(v) for v in value]
    return value


def _rows(trajectory: Trajectory, profile: str | None = None) -> list[dict]:
    """The steps as the report lists them: one row per message, thought, tool call and tool result. The steps of
    an agent it handed work to follow the result of that call."""
    rows: list[dict] = []

    def add(kind: str, content: str | None, tool: str | None = None) -> None:
        if content:
            rows.append({"kind": kind, "tool": tool, "content": content[:1200], "profile": profile})

    subagents = {sub.atif["trajectory_id"]: sub for sub in trajectory.subagents}
    for step in trajectory.steps:
        calls = step.get("tool_calls", [])
        names = {c["tool_call_id"]: c["function_name"] for c in calls}
        add("reasoning", step.get("reasoning_content"))
        add("assistant" if step["source"] == "agent" else step["source"], step["message"])
        for c in calls:
            text = c.get("extra", {}).get("raw_arguments") or json.dumps(c["arguments"], ensure_ascii=False)
            add("tool_call", text, c["function_name"])
        for r in step.get("observation", {}).get("results", []):
            add("tool_result", r.get("content") or "(empty)", names.get(r.get("source_call_id")))
            for ref in r.get("subagent_trajectory_ref", []):
                sub = subagents[ref["trajectory_id"]]
                rows += _rows(sub, sub.atif["agent"]["extra"]["profile"])
    return rows


def build(run_dir: Path) -> dict:
    meta, trajectories, scores = load_run(run_dir)
    if not scores:
        raise HarnessError(f"{run_dir}: not graded yet; run `hermes-evals grade {run_dir}`")
    traj = {r["run_id"]: Trajectory(r["trajectory"]) for r in trajectories}
    totals = {run_id: t.totals() for run_id, t in traj.items()}
    errors = {r["run_id"]: r["error"] for r in trajectories}
    cases: dict[str, dict] = {}
    for rs in scores:
        t = traj[rs.run_id]
        entry = cases.setdefault(rs.case_id, {
            "id": rs.case_id, "category": rs.category, "input": t.input, "runs": [],
        })
        entry["runs"].append({
            "run_id": rs.run_id, "rep": rs.rep, "passed": rs.passed, "scores": [asdict(sc) for sc in rs.scores],
            "error": errors[rs.run_id], "session_id": t.atif["session_id"], "model": t.atif["agent"].get("model_name"),
            "output": t.output[:3000], **totals[rs.run_id], "steps": _rows(t),
        })
    costs = [t["cost_usd"] for t in totals.values() if t["cost_usd"] is not None]
    return _clean({
        "meta": meta,
        "overall": asdict(_rate(scores)),
        "categories": {
            c: asdict(_rate([rs for rs in scores if rs.category == c])) for c in sorted({rs.category for rs in scores})
        },
        "totals": {
            "runs": len(scores),
            "passed": sum(rs.passed for rs in scores),
            "errors": sum(bool(e) for e in errors.values()),
            "cost_usd": sum(costs) if costs else None,
            "tokens": sum(t["total_tokens"] for t in totals.values()),
        },
        "cases": list(cases.values()),
        "failure_tags": failure_counts(run_dir, scores),
    })


def write(run_dir: Path) -> Path:
    data = build(run_dir)
    template = files("hermes_evals").joinpath("report_template.html").read_text()
    payload = json.dumps(data).replace("</", "<\\/")  # keep the JSON from closing the <script> tag
    out = run_dir / REPORT_FILE
    out.write_text(template.replace("/*__DATA__*/null", payload))
    return out


def summary(run_dir: Path) -> str:
    data = build(run_dir)
    o, t, m = data["overall"], data["totals"], data["meta"]

    def pct(x: float | None) -> str:
        return "n/a" if x is None else f"{100 * x:.0f}%"

    a = m["agent"]
    agent = f"{describe(a)}  ·  {a.get('model')}"
    lines = [
        f"{m['job']}  ·  {m['dataset']['name']} v{m['dataset']['version']}  ·  {agent}",
        f"pass rate {pct(o['rate'])}  (95% CI {pct(o['lo'])}–{pct(o['hi'])})  over {o['n_cases']} cases, {o['n_runs']} runs",
    ]
    for name, c in data["categories"].items():
        lines.append(f"  {name:<20} {pct(c['rate']):>5}  ({pct(c['lo'])}–{pct(c['hi'])})  n={c['n_runs']}")
    cost = "unknown" if t["cost_usd"] is None else f"${t['cost_usd']:.4f}"
    lines.append(f"errors {t['errors']}  ·  tokens {t['tokens']:,}  ·  agent cost {cost}")
    return "\n".join(lines)


def compare(before: Path, after: Path) -> str:
    """What changed between two graded runs, over the cases both ran."""
    old, new = build(before), build(after)
    old_cases, new_cases = ({c["id"]: c for c in run["cases"]} for run in (old, new))
    shared = [i for i in old_cases if i in new_cases]
    if not shared:
        raise HarnessError("these runs have no cases in common")

    def rate(case: dict) -> float:
        return sum(r["passed"] for r in case["runs"]) / len(case["runs"])

    def cost(cases: dict) -> str:
        """Per question, so runs with different repeats compare fairly."""
        known = [r["cost_usd"] for i in shared for r in cases[i]["runs"] if r["cost_usd"] is not None]
        return f"${sum(known) / len(known):.4f}" if known else "unknown"

    def line(label: str, ids: list[str]) -> str:
        a, b = (sum(rate(cases[i]) for i in ids) / len(ids) for cases in (old_cases, new_cases))
        return f"{label:<20} {100 * a:.0f}% → {100 * b:.0f}%  ({100 * (b - a):+.0f} points, n={len(ids)})"

    change = {i: rate(new_cases[i]) - rate(old_cases[i]) for i in shared}
    better, worse = [i for i in shared if change[i] > 0], [i for i in shared if change[i] < 0]
    lines = [f"before  {describe(old['meta']['agent'])}  ·  {old['meta']['agent'].get('model')}",
             f"after   {describe(new['meta']['agent'])}  ·  {new['meta']['agent'].get('model')}", "",
             line("pass rate", shared)]
    for name in sorted({new_cases[i]["category"] for i in shared}):
        lines.append(line(f"  {name}", [i for i in shared if new_cases[i]["category"] == name]))
    lines += [f"cost per question    {cost(old_cases)} → {cost(new_cases)}", ""]
    for label, ids in (("better", better), ("worse", worse)):
        lines += [f"{label:<7} {i}  {100 * rate(old_cases[i]):.0f}% → {100 * rate(new_cases[i]):.0f}%" for i in ids]
    lines.append(f"{len(better)} better, {len(worse)} worse, {len(shared) - len(better) - len(worse)} the same")
    if better or worse:
        p = sign_test(len(better), len(worse))
        lines.append(f"chance alone would do this {100 * p:.0f}% of the time"
                     + ("" if p < 0.05 else ": too few changes to be sure"))

    def asked(run: dict, cases: dict, i: str) -> tuple:
        grader = run["meta"]["grader"]
        return cases[i]["input"], grader["evaluators"].get(i), grader.get("expected", {}).get(i)

    if any(asked(old, old_cases, i) != asked(new, new_cases, i) for i in shared):
        lines.append("warning: some questions or checks differ between these runs, so the scores may not compare")
    if skipped := len(old_cases) + len(new_cases) - 2 * len(shared):
        lines.append(f"left out {skipped} cases that only one run has")
    return "\n".join(lines)


def export_failure_sheet(run_dir: Path) -> Path | None:
    """Write failure_tags.csv: one row per failed run, with a blank cause column to fill in."""
    _, trajectories, scores = load_run(run_dir)
    path = run_dir / TAGS_FILE
    failed = [rs for rs in scores if not rs.passed]
    if not failed or path.exists():
        return None
    responses = {r["run_id"]: Trajectory(r["trajectory"]).output for r in trajectories}
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run_id", "failed_evaluators", "response", f"cause ({'/'.join(CAUSES)})", "note"])
        for rs in failed:
            reasons = "; ".join(f"{sc.evaluator}: {sc.reason}" for sc in rs.scores if not sc.passed)
            w.writerow([rs.run_id, reasons or "run errored", responses.get(rs.run_id, ""), "", ""])
    return path


def failure_counts(run_dir: Path, scores: list[RunScore]) -> dict | None:
    path = run_dir / TAGS_FILE
    if not path.exists():
        return None
    tags = []
    with path.open(newline="") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            cause = row[3].strip().lower() if len(row) > 3 else ""
            if cause and cause not in CAUSES:
                raise HarnessError(f"{TAGS_FILE}: {row[0]} has cause {cause!r}; use one of {CAUSES}")
            if cause:
                tags.append(cause)
    if not tags:
        return None
    return {"counts": dict(Counter(tags)), "tagged": len(tags), "failed": sum(not rs.passed for rs in scores)}
