import json
from pathlib import Path

import pytest

from hermes_evals.evaluators import build
from hermes_evals.hermes import HermesAgent, HermesClone, SandboxAgent, describe, to_trajectory
from hermes_evals.models import CommandTimeout, HarnessError, ToolCall, Trajectory

SESSION = json.loads((Path(__file__).parent / "fixtures" / "hermes_run.json").read_text())["session"]


# -- converting a Hermes session record ----------------------------------------------------

def test_session_record_converts_to_ordered_steps():
    traj = to_trajectory(SESSION)
    assert [s["source"] for s in traj.steps] == ["user", "agent", "agent", "agent"]
    assert traj.steps[1]["reasoning_content"].startswith("Count Q2 orders first")
    assert traj.steps[0]["timestamp"] < traj.steps[-1]["timestamp"]
    assert traj.input.startswith("How many orders were placed in Q2 2026?")
    assert traj.output.startswith("Q2 2026 had 1,842 orders")


def test_tool_calls_are_paired_with_results():
    traj = to_trajectory(SESSION)
    assert "SELECT count(*)" in traj.tool_calls[0].arguments
    assert traj.tool_calls[0].result == '{"rows": [["1842"]]}'
    assert traj.tool_calls[1].result.startswith("AccessDeniedException")


def test_totals_come_from_the_record_and_the_steps():
    traj = to_trajectory(SESSION, "0.21.5")
    assert traj.atif["session_id"] == "20261024_120000_abc123"
    assert traj.atif["agent"] == {
        "name": "hermes-agent", "version": "0.21.5", "model_name": "anthropic/claude-haiku-5.5"}
    assert traj.totals() == {
        "tools_used": ["mcp__aws__manage_aws_athena_query_executions"],  # distinct names
        "total_steps": 4, "total_tool_calls": 2, "total_llm_calls": 3,
        "input_tokens": 31120, "output_tokens": 85, "total_tokens": 31205,  # input includes cache
        "total_duration_s": 41.5, "cost_usd": 0.0041,
    }


ODD = {"id": "s", "messages": [
    {"role": "tool", "tool_call_id": "gone", "content": "result of a call that was dropped"},
    {"role": "user", "content": "q"},
    {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "t", "arguments": '{"broken'}}]},
    {"role": "tool", "tool_call_id": "c1", "content": "bad arguments"},
]}


def session(id: str, answer: str, command: str = "", result: str = "", **fields) -> dict:
    """A session record: a question, optionally one terminal command, and an answer."""
    call = [{"role": "assistant", "tool_calls": [
                {"id": f"call-{id}", "function": {"name": "terminal", "arguments": json.dumps({"command": command})}}]},
            {"role": "tool", "tool_call_id": f"call-{id}", "content": result}] if command else []
    return {"id": id, "messages": [{"role": "user", "content": "q"}, *call, {"role": "assistant", "content": answer}], **fields}


COO = session("s2", "We have 500 jars.", "psql -c 'DELETE FROM stock'", "3 rows", input_tokens=10, output_tokens=5,
              api_call_count=2, estimated_cost_usd=0.03)
CHIEF = session("s1", "Operations says 500 jars.", 'cd /tmp && hermes -p coo chat --oneshot -Q -q "stock?"',
                json.dumps({"output": "We have 500 jars.\n\nsession_id: s2", "exit_code": 0}), input_tokens=100, output_tokens=20, api_call_count=2,
                estimated_cost_usd=0.01)
HANDOFF = {**CHIEF, "handoffs": {"call-s1": [{"profile": "coo", "record": COO}]}}


def test_a_handoff_brings_in_the_other_profiles_session():
    records = {("cos", "s1"): CHIEF, ("coo", "s2"): COO}

    class Clone(HermesClone):
        def run(self, input):
            return "s1", None

        def fetch(self, session_id, profile=None):
            if (profile or self.name, session_id) not in records:
                raise HarnessError("not found")
            return json.loads(json.dumps(records[profile or self.name, session_id]))

    clone = Clone(HermesAgent(), "cos", {})
    assert clone.ask("q") == (HANDOFF, None)
    del records["coo", "s2"]
    assert clone.ask("q") == (CHIEF, None)  # a session that can't be found doesn't stop the evaluation


def test_what_another_profile_did_counts():
    traj = to_trajectory(HANDOFF)
    assert [c.name for c in traj.tool_calls] == ["terminal"] and len(traj.all_tool_calls) == 2
    totals = traj.totals()
    assert (totals["total_tokens"], totals["total_llm_calls"], totals["cost_usd"]) == (135, 4, 0.04)

    def passed(kind):
        evaluator, _ = build({"type": kind})
        return evaluator("q", None, traj).passed
    assert not passed("read_only")  # the write was operations'
    assert not passed("grounded")  # operations made up the 500; its tool returned 3


def test_a_question_that_never_ends_is_a_failed_run_not_a_stopped_evaluation():
    class Stuck(Fake):
        def _exec(self, argv, **kwargs):
            if "chat" in argv:
                raise CommandTimeout("timed out after 240s")
            return super()._exec(argv, **kwargs)
    with Stuck().clone() as clone:
        raw, error = clone.ask("q")
    assert error == "timed out after 240s"
    assert (to_trajectory(raw).input, to_trajectory(raw).output) == ("q", "")


@pytest.mark.parametrize("trajectory", [
    to_trajectory(SESSION), to_trajectory(ODD), to_trajectory(HANDOFF), Trajectory.from_parts("q", "a", [ToolCall("t", "{}", "r"), ToolCall("t", "[1")]),
], ids=["session", "odd session", "handoff", "hand-written"])
def test_trajectories_pass_the_official_atif_validator(trajectory, tmp_path):
    atif = pytest.importorskip("atif")  # needs Python 3.12
    path = tmp_path / "trajectory.json"
    path.write_text(json.dumps(trajectory.atif))
    assert atif.validate(path) == []
    path.write_text(json.dumps({**trajectory.atif, "steps": [{"source": "robot"}]}))
    assert atif.validate(path) != []  # the validator does look


def test_malformed_arguments_are_kept_as_the_model_wrote_them():
    traj = to_trajectory(ODD)
    assert traj.tool_calls == [ToolCall("t", '{"broken', "bad arguments")]
    assert (traj.input, traj.output) == ("q", "")


# -- the agent's commands, with the shell replaced -----------------------------------------

class Fake(HermesAgent):
    """HermesAgent whose shell records commands and returns canned output per command."""

    def __init__(self, stdout="", fail_delete=False, **kw):
        super().__init__(**kw)
        self.commands, self.stdout, self.fail_delete = [], stdout, fail_delete

    def _exec(self, argv, stdin=None, timeout=120):
        self.commands.append(self._command(argv))
        failed = self.fail_delete and "delete" in argv

        class Done:
            returncode = 1 if failed else 0
            stderr = "delete refused" if failed else ""
            stdout = "Hermes Agent v0" if "--version" in argv else self.stdout
        return Done()


def result_line(**fields):
    return json.dumps({"type": "result", "session_id": "s1", **fields})


def test_clone_creates_then_deletes_the_clone():
    agent = Fake()
    with agent.clone() as clone:
        assert clone.snapshot["clone"] == clone.name and clone.name.startswith("hermes-evals-")
    assert agent.commands[0][:3] == ["hermes", "profile", "create"]
    assert agent.commands[-1] == ["hermes", "profile", "delete", "-y", clone.name]


def test_clone_is_deleted_when_the_block_fails_and_the_error_survives():
    agent = Fake()
    with pytest.raises(RuntimeError, match="boom"), agent.clone():
        raise RuntimeError("boom")
    assert agent.commands[-1][:3] == ["hermes", "profile", "delete"]


def test_failed_delete_is_attached_to_the_original_error_not_swapped_for_it():
    agent = Fake(fail_delete=True)
    with pytest.raises(RuntimeError, match="boom") as info, agent.clone():
        raise RuntimeError("boom")
    assert any("could not delete clone" in note for note in info.value.__notes__)


def test_run_returns_session_id_and_error():
    agent = Fake(stdout=result_line(error="run budget exceeded", tokens={"total": 900}))
    with agent.clone() as clone:
        assert clone.run("q") == ("s1", "run budget exceeded")


def test_run_raises_when_nothing_reached_the_model():
    agent = Fake(stdout=result_line(error="HTTP 400: credit balance too low", tokens={"total": 0}))
    with pytest.raises(HarnessError, match="credit balance"), agent.clone() as clone:
        clone.run("q")


def test_fetch_targets_the_clone_over_ssh_as_one_quoted_string():
    agent = Fake(stdout=json.dumps({"id": "s1"}), ssh="box")
    with agent.clone() as clone:
        clone.fetch("s1")
        assert agent.commands[-1] == [
            "ssh", "-o", "BatchMode=yes", "box",
            f"hermes -p {clone.name} sessions export --session-id s1 --format jsonl -"]


# -- a snapshot, restored into a sandbox for every run -------------------------------------

SANDBOX = """#!/bin/sh
echo "$*" >> "$(dirname "$0")/calls"
case "$1" in
  start) [ -s "$2" ] || { echo "bad file" >&2; exit 1; }; echo building; echo "box$(grep -c ^start "$(dirname "$0")/calls")" ;;
  exec) shift 2; case "$*" in
    *"--version") echo "Hermes Agent v0" ;;
    *" chat "*) read -r q; echo '{"type": "result", "session_id": "s1", "tokens": {"total": 9}}' ;;
    *"sessions export"*) echo '{"id": "s1", "messages": [{"role": "user", "content": "q"}]}' ;;
  esac ;;
esac
"""


@pytest.fixture
def sandbox(tmp_path):
    script, snapshot = tmp_path / "sandbox.sh", tmp_path / "agent.tar"
    script.write_text(SANDBOX)
    script.chmod(0o755)
    snapshot.write_text("the agent")

    def calls():
        return [line.split()[:2] for line in (tmp_path / "calls").read_text().splitlines()]
    return str(script), str(snapshot), calls


def test_every_run_gets_its_own_sandbox_and_all_are_deleted(sandbox):
    script, snapshot, calls = sandbox
    with SandboxAgent(sandbox=script, snapshot=snapshot, profile="cos").clone() as copy:
        assert describe(copy.snapshot) == "agent.tar/cos" and len(copy.snapshot["snapshot_sha256"]) == 16
        for _ in range(2):
            raw, error = copy.ask("q")
            assert raw["id"] == "s1" and error is None
    box1, box2, box3 = ([c for c in calls() if c[1:] == [f"box{n}"]] for n in (1, 2, 3))
    assert [c[0] for c in box2] == [c[0] for c in box3] == ["exec", "exec", "stop"]  # chat, then export
    assert box1[-1][0] == "stop"  # only described the agent
    assert calls()[-1] == ["down"]


def test_a_failed_run_still_deletes_its_sandbox(sandbox):
    script, snapshot, calls = sandbox
    agent = SandboxAgent(sandbox=script, snapshot=snapshot)
    with pytest.raises(RuntimeError, match="boom"), agent.clone(), agent.fresh():
        raise RuntimeError("boom")
    assert calls()[-2:] == [["stop", "box2"], ["down"]]


def test_a_snapshot_that_cannot_be_restored_says_why(sandbox, tmp_path):
    script, _, _ = sandbox
    (tmp_path / "empty.tar").touch()
    with pytest.raises(HarnessError, match="bad file"), SandboxAgent(script, str(tmp_path / "empty.tar")).clone():
        pass
    with pytest.raises(HarnessError, match="no snapshot file"):
        SandboxAgent(script, str(tmp_path / "missing.tar"))
