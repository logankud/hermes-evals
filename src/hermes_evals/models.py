"""Record types shared across the harness."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

# The newest version that Phoenix imports; it rejects 2.0.
ATIF_VERSION = "ATIF-v1.7"


class HarnessError(RuntimeError):
    """A setup problem (bad config, unreachable host, provider rejected the key). Never scored."""


class CommandTimeout(HarnessError):
    """A command took too long. While the agent is answering, that is the agent's failure, and is scored."""


@dataclass
class Case:
    """One dataset entry: the input to send the agent, and what we expect of what it does."""

    id: str
    input: str
    category: str
    expected: Any = None  # default expectation, used by evaluators that don't set their own
    evaluators: list[dict[str, Any]] = field(default_factory=list)
    reference: str | None = None  # the reference solution: how the expected answer was found (a query, a script)


@dataclass
class ToolCall:
    name: str
    arguments: str  # as JSON text
    result: str | None = None


@dataclass
class Trajectory:
    """What the agent did for one input: an ATIF document, and the parts of it that evaluators read.

    ATIF (https://github.com/harbor-framework/atif) is an open format for agent runs. Nothing here is specific to
    Hermes; `hermes.to_trajectory()` does that conversion. Evaluators read this and nothing else.
    """

    atif: dict[str, Any]

    @classmethod
    def from_parts(cls, input: str, output: str, tool_calls: list[ToolCall] | None = None) -> Trajectory:
        """A minimal trajectory, for tests and calibration records written by hand."""
        steps: list[dict[str, Any]] = [{"source": "user", "message": input}]
        if tool_calls:
            ids = [f"call_{n}" for n in range(1, len(tool_calls) + 1)]
            steps.append({
                "source": "agent", "message": "",
                "tool_calls": [atif_tool_call(i, c.name, c.arguments) for i, c in zip(ids, tool_calls, strict=True)],
                "observation": {"results": [{"source_call_id": i, "content": c.result}
                                            for i, c in zip(ids, tool_calls, strict=True) if c.result is not None]},
            })
        steps.append({"source": "agent", "message": output})
        return cls(atif_document({"name": "unknown", "version": "unknown"}, steps))

    @property
    def steps(self) -> list[dict[str, Any]]:
        return self.atif["steps"]

    @property
    def input(self) -> str:
        """The user message the agent actually received, as recorded."""
        return next((s["message"] for s in self.steps if s["source"] == "user"), "")

    @property
    def output(self) -> str:
        """The agent's final response."""
        return next((s["message"] for s in reversed(self.steps) if s["source"] == "agent" and s["message"]), "").strip()

    @property
    def tool_calls(self) -> list[ToolCall]:
        """Every call attempted, in order, paired with its result."""
        calls = []
        for step in self.steps:
            results = {r.get("source_call_id"): r.get("content") for r in step.get("observation", {}).get("results", [])}
            for c in step.get("tool_calls", []):
                raw = c.get("extra", {}).get("raw_arguments")
                text = json.dumps(c["arguments"], ensure_ascii=False) if raw is None else raw
                calls.append(ToolCall(c["function_name"], text, results.get(c["tool_call_id"])))
        return calls

    @property
    def subagents(self) -> list[Trajectory]:
        """The runs of other agents that this one handed work to."""
        return [Trajectory(doc) for doc in self.atif.get("subagent_trajectories", [])]

    @property
    def all_tool_calls(self) -> list[ToolCall]:
        """The agent's own calls, then those of every agent it handed work to."""
        return self.tool_calls + [c for sub in self.subagents for c in sub.all_tool_calls]

    @property
    def evidence(self) -> list[str]:
        """Every tool result. For a handoff that is what the other agent's tools returned, not what it said."""
        found = [r.get("content") or "" for step in self.steps for r in step.get("observation", {}).get("results", [])
                 if not r.get("subagent_trajectory_ref")]
        return found + [text for sub in self.subagents for text in sub.evidence]

    def totals(self) -> dict[str, Any]:
        """The run's counts and spend, for the log and the report. All but `total_steps`, `tools_used` and the
        duration include the agents it handed work to. Input tokens include cached ones."""
        m = self.atif.get("final_metrics", {})
        extra, subs = m.get("extra", {}), [sub.totals() for sub in self.subagents]

        def plus_subs(own: int, key: str) -> int:
            return own + sum(s[key] for s in subs)

        tokens_in = plus_subs(m.get("total_prompt_tokens", 0), "input_tokens")
        tokens_out = plus_subs(m.get("total_completion_tokens", 0), "output_tokens")
        costs = [c for c in (m.get("total_cost_usd"), *(s["cost_usd"] for s in subs)) if c is not None]
        return {
            "tools_used": list(dict.fromkeys(c.name for c in self.tool_calls)),
            "total_steps": len(self.steps), "total_tool_calls": len(self.all_tool_calls),
            "total_llm_calls": plus_subs(extra.get("llm_calls", 0), "total_llm_calls"),
            "input_tokens": tokens_in, "output_tokens": tokens_out, "total_tokens": tokens_in + tokens_out,
            "cost_usd": sum(costs) if costs else None, "total_duration_s": extra.get("duration_s", 0.0),
        }


def atif_document(agent: dict[str, Any], steps: list[dict[str, Any]], **fields: Any) -> dict[str, Any]:
    """An ATIF document from its steps, which are numbered here."""
    numbered = [{"step_id": n, **step} for n, step in enumerate(steps, 1)]
    return {"schema_version": ATIF_VERSION, **fields, "agent": agent, "steps": numbered}


def atif_tool_call(call_id: str, name: str, arguments: str) -> dict[str, Any]:
    """ATIF arguments are an object, so arguments the model got wrong are kept as text in `extra`."""
    call: dict[str, Any] = {"tool_call_id": call_id, "function_name": name, "arguments": {}}
    try:
        parsed = json.loads(arguments or "{}")
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, dict):
        call["arguments"] = parsed
    else:
        call["extra"] = {"raw_arguments": arguments}
    return call


@dataclass
class Score:
    evaluator: str
    score: float  # 0.0 to 1.0
    passed: bool
    reason: str

    def __post_init__(self):
        # Catches buggy custom evaluators; NaN fails this check too.
        if not 0.0 <= self.score <= 1.0:
            raise HarnessError(f"evaluator {self.evaluator!r} returned score {self.score}; scores must be from 0 to 1")


@dataclass
class RunScore:
    """The verdict for one run (one case, one repeat): every evaluator's Score, and whether the run passed."""

    run_id: str
    case_id: str
    rep: int
    category: str
    passed: bool
    scores: list[Score]

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RunScore:
        """Read back a line of scores.jsonl."""
        return cls(**{**d, "scores": [Score(**s) for s in d["scores"]]})
