"""The Hermes agent under test: a profile on this machine or over SSH, or a copy restored from a snapshot file.

A profile is tested on a throwaway clone. Every inference run happens on a throwaway clone of the profile:

    with agent.clone() as clone:        # hermes profile create <clone> --clone --clone-from <profile>
        clone.snapshot                  # what is under test: model, MCP servers, skills, fingerprints
        clone.run(input)                # hermes -p <clone> chat ... -> (session_id, error)
        clone.fetch(session_id)         # hermes -p <clone> sessions export ... -> raw record
                                        # leaving the block deletes the clone, however it is left

    clone.ask(input)                    # run + fetch, with any handoffs -> (raw record, error)
    to_trajectory(raw)                  # raw record -> Trajectory (ATIF), used by infer and again by grade

The clone carries config, credentials, SOUL.md, skills and MCP servers, but not memories, session history or
messaging channels, so eval runs can't change the real profile or reach its chat channels. Records must be
fetched inside the block, because the sessions live in the clone.

A snapshot (SandboxAgent) is restored afresh for every run, so nothing one case teaches or changes reaches the next.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shlex
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from .models import CommandTimeout, HarnessError, Trajectory, atif_document, atif_tool_call

SOURCE_TAG = "hermes-evals"  # session source tag inside the clone

# One profile hands work to another by running `hermes -p <profile> chat ...`, which prints the new session's ID.
_HANDOFF_PROFILE = re.compile(r"\bhermes\s(?:[^|;&\n]*?\s)?(?:-p|--profile)[ =]([\w-]+)")
_HANDOFF_SESSION = re.compile(r"session_id: (\w+)")  # inside JSON, so a literal \n can come right before it

logger = logging.getLogger(__name__)


class HermesAgent:
    """A Hermes profile to evaluate, and how to reach it. Holds settings only; runs happen on clones."""

    def __init__(
        self,
        ssh: str | None = None,
        profile: str = "default",
        model: str | None = None,
        provider: str | None = None,
        max_turns: int = 10,
        run_budget_s: int = 180,
        hermes_bin: str = "hermes",
    ):
        self.ssh, self.profile, self.hermes_bin = ssh, profile, hermes_bin
        self.model, self.provider = model, provider
        self.max_turns, self.run_budget_s = max_turns, run_budget_s

    @contextmanager
    def clone(self) -> Iterator[HermesClone]:
        name = f"hermes-evals-{datetime.now():%Y%m%d%H%M%S}"
        out = self._hermes(["profile", "create", name, "--clone", "--clone-from", self.profile, "--no-alias"])
        if out.returncode != 0:
            raise HarnessError(f"could not clone profile {self.profile!r}: {_tail(out)}")
        try:
            yield HermesClone(self, name, self._snapshot(name))
        except BaseException as exc:
            # Delete even on failure or Ctrl-C, but never let a failed delete hide the original error.
            try:
                self._delete(name)
            except HarnessError as cleanup:
                exc.add_note(f"also: {cleanup}")
            raise
        self._delete(name)

    def _delete(self, name: str) -> None:
        out = self._hermes(["profile", "delete", "-y", name], timeout=300)
        if out.returncode != 0:
            raise HarnessError(f"could not delete clone {name!r}; remove it with "
                               f"`hermes profile delete -y {name}`: {_tail(out)}")

    def _snapshot(self, name: str) -> dict[str, Any]:
        """What is under test, with no secrets: names, counts and fingerprints only."""
        show = self._hermes(["profile", "show", name]).stdout
        fields = dict(line.split(":", 1) for line in show.splitlines() if ":" in line and not line.startswith(" "))
        path = fields.get("Path", "").strip()
        config = yaml.safe_load(self._exec(["cat", f"{path}/config.yaml"]).stdout) or {}
        soul = self._exec(["cat", f"{path}/SOUL.md"]).stdout
        model_cfg = config.get("model") or {}
        return {
            "ssh": self.ssh,  # None when Hermes runs on this machine
            "profile": self.profile,
            "clone": name,
            "hermes_version": self._hermes(["--version"]).stdout.splitlines()[0].strip(),
            "model": self.model or model_cfg.get("default"),
            "provider": self.provider or model_cfg.get("provider"),
            "toolsets": config.get("toolsets"),
            "mcp_servers": sorted((config.get("mcp_servers") or {}).keys()),
            "plugins": (config.get("plugins") or {}).get("enabled"),
            "skills": fields.get("Skills", "").strip(),
            "soul_sha256": hashlib.sha256(soul.encode()).hexdigest()[:16],
            "config_sha256": hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()[:16],
            "max_turns": self.max_turns,
            "run_budget_s": self.run_budget_s,
        }

    # -- shell plumbing ---------------------------------------------------------------------

    def _hermes(self, args: list[str], profile: str | None = None, stdin: str | None = None, timeout: float = 120):
        prefix = [self.hermes_bin] + (["-p", profile] if profile else [])
        return self._exec(prefix + args, stdin=stdin, timeout=timeout)

    def _command(self, argv: list[str]) -> list[str]:
        return ["ssh", "-o", "BatchMode=yes", self.ssh, shlex.join(argv)] if self.ssh else argv

    def _exec(self, argv: list[str], stdin: str | None = None, timeout: float = 120):
        cmd = self._command(argv)
        try:
            proc = subprocess.run(cmd, input=stdin, capture_output=True, text=True, timeout=timeout, check=False)
        except FileNotFoundError as exc:
            raise HarnessError(f"'{cmd[0]}' not found. Is Hermes installed and on PATH?") from exc
        except subprocess.TimeoutExpired as exc:
            raise CommandTimeout(f"timed out after {timeout:.0f}s: {shlex.join(cmd)}") from exc
        if proc.returncode == 255 and self.ssh:
            raise HarnessError(f"ssh to {self.ssh} failed: {proc.stderr.strip()[-300:]}")
        return proc


class SandboxAgent(HermesAgent):
    """A whole agent restored from a snapshot file, once per run, in a throwaway sandbox.

    `sandbox` is a command that knows how to make one. The harness calls:
        <sandbox> start FILE     restore FILE into a new sandbox; the last line printed is its ID
        <sandbox> exec ID CMD    run CMD in it, with stdin
        <sandbox> stop ID        delete it
        <sandbox> down           clean up anything shared, after the last run
    So the same evaluation works with Docker here, in CI, or with a hosted sandbox.
    """

    START_TIMEOUT_S = 1800  # the first start may build an image

    def __init__(self, sandbox: str, snapshot: str, **settings: Any):
        super().__init__(**settings)
        if self.ssh:
            raise HarnessError("a snapshot runs in a sandbox, so it can't be combined with ssh")
        if not Path(snapshot).is_file():
            raise HarnessError(f"no snapshot file at {snapshot}")
        self.sandbox, self.snapshot_file, self._id = shlex.split(sandbox), snapshot, None

    def _command(self, argv: list[str]) -> list[str]:
        return [*self.sandbox, "exec", self._id, *argv] if self._id else argv

    @contextmanager
    def fresh(self) -> Iterator[None]:
        """A new sandbox, holding exactly what the snapshot holds. Commands go to it inside the block."""
        out = self._exec([*self.sandbox, "start", self.snapshot_file], timeout=self.START_TIMEOUT_S)
        if out.returncode != 0 or not out.stdout.strip():
            raise HarnessError(f"could not start a sandbox: {_tail(out)}")
        sandbox_id = out.stdout.strip().splitlines()[-1]
        self._id = sandbox_id
        try:
            yield
        finally:
            self._id = None
            self._exec([*self.sandbox, "stop", sandbox_id])

    @contextmanager
    def clone(self) -> Iterator[SandboxRuns]:
        try:
            with self.fresh():
                snapshot = self._snapshot(self.profile)
            snapshot["snapshot"] = Path(self.snapshot_file).name
            snapshot["snapshot_sha256"] = hashlib.sha256(Path(self.snapshot_file).read_bytes()).hexdigest()[:16]
            yield SandboxRuns(self, self.profile, snapshot)
        finally:
            self._exec([*self.sandbox, "down"])


class HermesClone:
    """A live, throwaway clone of the profile. Only exists inside `with agent.clone() as clone:`."""

    def __init__(self, agent: HermesAgent, name: str, snapshot: dict[str, Any]):
        self.agent, self.name, self.snapshot = agent, name, snapshot

    def run(self, input: str) -> tuple[str, str | None]:
        """Run one input. Returns (session_id, error); raises if nothing reached the model."""
        a = self.agent
        args = ["chat", "--query-file", "-", "--format", "stream-json", "--source", SOURCE_TAG]
        args += (["--model", a.model] if a.model else []) + (["--provider", a.provider] if a.provider else [])
        args += ["--max-turns", str(a.max_turns), "--run-budget", str(a.run_budget_s)]
        # The input goes through stdin so quotes and $(...) in cases never meet a shell.
        out = a._hermes(args, profile=self.name, stdin=input, timeout=a.run_budget_s + 60)
        events = [json.loads(line) for line in out.stdout.splitlines() if line.startswith("{")]
        result = next((e for e in reversed(events) if e.get("type") == "result"), None)
        if result is None:
            raise HarnessError(f"hermes chat returned no result event: {_tail(out)}")
        error = result.get("error")
        if error and not (result.get("tokens") or {}).get("total"):
            # Nothing reached the model: a setup problem (key, credit, provider), not an agent result.
            raise HarnessError(f"provider error before any output: {error}")
        return result["session_id"], error

    def fetch(self, session_id: str, profile: str | None = None) -> dict[str, Any]:
        """The session's raw record, exactly as `hermes sessions export` gives it."""
        args = ["sessions", "export", "--session-id", session_id, "--format", "jsonl", "-"]
        out = self.agent._hermes(args, profile=profile or self.name)
        rows = [json.loads(line) for line in out.stdout.splitlines() if line.startswith("{")]
        if not rows:
            raise HarnessError(f"session {session_id} could not be exported: {_tail(out)}")
        return rows[0]

    def ask(self, input: str) -> tuple[dict[str, Any], str | None]:
        """Run one input and return its raw record, and an error if the run ended badly."""
        try:
            session_id, error = self.run(input)
        except CommandTimeout as exc:  # one stuck question must not end the evaluation
            return {"id": "timed-out", "messages": [{"role": "user", "content": input}]}, str(exc)
        raw = self.fetch(session_id)
        self._add_handoffs(raw, seen={session_id})
        return raw, error

    def _add_handoffs(self, raw: dict[str, Any], seen: set[str]) -> None:
        """Add the record of every session this one started in another profile, as
        `raw["handoffs"][tool call ID] = [{"profile", "record"}, ...]`."""
        messages = raw.get("messages") or []
        commands = {tc["id"]: tc["function"].get("arguments") or ""
                    for m in messages for tc in m.get("tool_calls") or []}
        for msg in messages:
            call_id = msg.get("tool_call_id")
            profiles = dict.fromkeys(_HANDOFF_PROFILE.findall(commands.get(call_id, "")))
            for session_id in _HANDOFF_SESSION.findall(str(msg.get("content") or "")) if profiles else []:
                if session_id in seen:
                    continue
                seen.add(session_id)
                for profile in profiles:
                    try:
                        record = self.fetch(session_id, profile)
                    except HarnessError:
                        continue
                    self._add_handoffs(record, seen)
                    raw.setdefault("handoffs", {}).setdefault(call_id, []).append({"profile": profile, "record": record})
                    break
                else:
                    logger.warning("handed-off session %s was not found; its steps are missing", session_id)


class SandboxRuns(HermesClone):
    """Like a clone, but every question goes to a new sandbox."""

    agent: SandboxAgent

    def ask(self, input: str) -> tuple[dict[str, Any], str | None]:
        with self.agent.fresh():
            return super().ask(input)


def describe(snapshot: dict[str, Any]) -> str:
    """Which agent a run tested, e.g. `my-vps/default` or `agent.tar/chief-of-staff`."""
    where = snapshot.get("snapshot") or snapshot.get("ssh") or "local"
    return f"{where}/{snapshot.get('profile')}"


def _tail(proc) -> str:
    return (proc.stderr or proc.stdout or "").strip()[-300:]


def to_trajectory(raw: dict[str, Any], version: str = "unknown") -> Trajectory:
    """Convert a `hermes sessions export` row into a Trajectory. Pure: no I/O, so stored records can be
    re-converted at grading time with the current code. `version` is the Hermes version, which the row lacks."""
    steps: list[dict[str, Any]] = []
    subagents: list[dict[str, Any]] = []
    step_of: dict[str, dict[str, Any]] = {}  # tool call ID -> the step that made the call
    for msg in raw.get("messages") or []:
        role, content = msg.get("role"), msg.get("content") or ""
        step: dict[str, Any] = {"message": content}
        if msg.get("timestamp"):
            step["timestamp"] = _iso(msg["timestamp"])
        if role == "user":
            steps.append({"source": "user", **step})
        elif role == "assistant":
            step["source"] = "agent"
            reasoning = msg.get("reasoning") or msg.get("reasoning_content")
            if reasoning:
                step["reasoning_content"] = reasoning
            for tc in msg.get("tool_calls") or []:
                call = atif_tool_call(tc["id"], tc["function"]["name"], tc["function"].get("arguments") or "")
                step.setdefault("tool_calls", []).append(call)
                step_of[tc["id"]] = step
            steps.append(step)
        elif role == "tool":
            result: dict[str, Any] = {"content": content}
            owner = step_of.get(msg.get("tool_call_id"))
            if owner is None:  # its call is no longer in the record, e.g. after Hermes shortened a long chat
                owner = {**step, "source": "system", "message": ""}
                steps.append(owner)
            else:
                result["source_call_id"] = msg["tool_call_id"]
            for handoff in (raw.get("handoffs") or {}).get(msg.get("tool_call_id"), []):
                doc = to_trajectory(handoff["record"], version).atif
                doc["trajectory_id"] = doc["session_id"]
                doc["agent"]["extra"] = {"profile": handoff["profile"]}
                subagents.append(doc)
                result.setdefault("subagent_trajectory_ref", []).append({"trajectory_id": doc["trajectory_id"]})
            owner.setdefault("observation", {"results": []})["results"].append(result)

    prompt_tokens = ("input_tokens", "cache_read_tokens", "cache_write_tokens")  # ATIF counts cached ones too
    metrics: dict[str, Any] = {
        "total_prompt_tokens": sum(int(raw.get(k) or 0) for k in prompt_tokens),
        "total_completion_tokens": int(raw.get("output_tokens") or 0),
        "total_cached_tokens": int(raw.get("cache_read_tokens") or 0),
        "total_steps": len(steps),
        "extra": {"llm_calls": int(raw.get("api_call_count") or 0)},
    }
    cost = raw.get("actual_cost_usd") or raw.get("estimated_cost_usd")
    if cost is not None:
        metrics["total_cost_usd"] = float(cost)
    if raw.get("started_at") and raw.get("ended_at"):
        metrics["extra"]["duration_s"] = round(raw["ended_at"] - raw["started_at"], 2)
    agent = {"name": "hermes-agent", "version": version}
    if raw.get("model"):
        agent["model_name"] = raw["model"]
    fields = {"subagent_trajectories": subagents} if subagents else {}
    return Trajectory(atif_document(agent, steps, session_id=raw["id"], final_metrics=metrics, **fields))


def _iso(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, UTC).isoformat().replace("+00:00", "Z")
