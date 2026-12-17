"""Compact working memory, evidence references and graph-step snapshots."""
import json
import logging
from time import perf_counter
from functools import wraps
from typing import Any

from pydantic import ValidationError
from schemas import AgentState, NextAction, StateSnapshot
from tool_schemas import (CalculatorInput, FileInput, SearchInput, Observation,
                          CalculatorOutput, FileOutput, SearchOutput)

MAX_NOTES = 8
NOTE_CHARS = 300
HISTORY_LIMIT = 12
CONTEXT_RESULTS = 6
INPUTS = {"calculate": ("calculator", CalculatorInput),
          "read_file": ("read_local_file", FileInput),
          "search": ("text_search", SearchInput)}


def clip(value: str, limit: int) -> str:
    return value if len(value) <= limit else value[:limit-1] + "…"


def action_key(action: NextAction | None) -> str | None:
    """Same validated tool + same args (including defaults) => same cache key."""
    if action is None or action.action not in INPUTS:
        return None
    name, schema = INPUTS[action.action]
    try:
        args = schema.model_validate(action.tool_args).model_dump(mode="json")
    except ValidationError:
        return None  # Invalid calls must reach tool validation, not hit cache.
    return name + ":" + json.dumps(args, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def compact_result(obs: Observation) -> dict[str, Any]:
    """Preserve useful typed facts; never forward full file bodies as memory."""
    result = obs.result
    if not obs.ok:
        data = {"error": clip(obs.error or "unknown error", NOTE_CHARS)}
    elif isinstance(result, CalculatorOutput):
        data = result.model_dump(mode="json")
    elif isinstance(result, FileOutput):
        data = {"filename": result.filename, "excerpt": clip(result.content, 500),
                "excerpt_truncated": len(result.content) > 500, "tool_truncated": result.truncated}
    elif isinstance(result, SearchOutput):
        data = {"query": result.query, "match_count": len(result.matches),
                "matches": [{"filename": h.filename, "line": h.line, "text": clip(h.text, 180)}
                            for h in result.matches[:3]], "skipped_files": result.skipped_files}
    else:
        data = {}
    return {"tool": obs.tool, "ok": obs.ok, "result": data}


def summarize(obs: Observation) -> str:
    r = obs.result
    if not obs.ok:
        text = f"{obs.tool}: ошибка: {obs.error}"
    elif isinstance(r, CalculatorOutput):
        text = f"{r.expression} = {r.result}"
    elif isinstance(r, FileOutput):
        text = f"Прочитан {r.filename}; {len(r.content)} символов; truncated={r.truncated}"
    elif isinstance(r, SearchOutput):
        first = f"; первый: {r.matches[0].filename}:{r.matches[0].line}" if r.matches else ""
        text = f"Поиск {r.query}: совпадений {len(r.matches)}{first}"
    else:
        text = f"{obs.tool}: результат получен"
    return clip(text, NOTE_CHARS)


def add_history(state: AgentState, role: str, content: str) -> list[dict[str, str]]:
    return [*state.history, {"role": role, "content": clip(content, 1200)}][-HISTORY_LIMIT:]


def latest_search(state: AgentState) -> SearchOutput | None:
    refs = sorted(state.tool_results.values(), key=lambda r: r.last_used_step, reverse=True)
    for ref in refs:
        if ref.tool == "text_search" and ref.observation_index < len(state.observations):
            obs = state.observations[ref.observation_index]
            if obs.ok and isinstance(obs.result, SearchOutput):
                return obs.result
    # Compatibility with earlier states and direct node tests.
    for obs in reversed(state.observations):
        if obs.ok and isinstance(obs.result, SearchOutput):
            return obs.result
    return None


def planning_memory(state: AgentState) -> dict[str, Any]:
    refs = sorted(state.tool_results.values(), key=lambda r: r.last_used_step, reverse=True)
    indices = [r.observation_index for r in refs[:CONTEXT_RESULTS]]
    if not refs:
        indices = list(range(max(0, len(state.observations)-CONTEXT_RESULTS), len(state.observations)))
    # Keep the last search available even if other tools were called afterwards.
    search = next((r.observation_index for r in refs if r.tool == "text_search"), None)
    if search is not None and search not in indices:
        indices = [*indices[:CONTEXT_RESULTS-1], search]
    return {"notes": state.notes[-MAX_NOTES:],
            "tool_results": [compact_result(state.observations[i]) for i in indices if i < len(state.observations)],
            "done_criteria": [{"step": c.step, "status": c.status, "reused": c.reused} for c in state.done_criteria],
            "omitted_results": max(0, len(state.observations)-len(indices))}


def with_snapshot(name, node):
    """Record the state AFTER each actual graph node, not a separate fake loop."""
    @wraps(node)
    def wrapped(state: AgentState) -> dict:
        logger = logging.getLogger(__name__)
        logger.info("node_start: node=%s step_before=%s", name, state.current_step)
        started = perf_counter()
        try:
            update = node(state)
        except Exception as exc:
            logger.error("node_error: node=%s step=%s error_type=%s", name, state.current_step, type(exc).__name__)
            raise
        elapsed = round((perf_counter() - started) * 1000, 3)
        after = state.model_copy(update=update)
        dispatch = None
        if name == "acting":
            if after.pending_reuse_index is not None:
                dispatch = "reused"
            elif after.tool_invocations > state.tool_invocations:
                dispatch = "called"
            elif after.stop_reason == "bad_arguments":
                dispatch = "rejected"
            else:
                dispatch = "not_invoked"
        snapshot = StateSnapshot(node=name, elapsed_ms=elapsed,
                                 tool_invocations=after.tool_invocations, tool_dispatch=dispatch, step=after.current_step, status=after.status,
                                 observations=len(after.observations), tool_results=len(after.tool_results),
                                 notes=len(after.notes), last_note=after.notes[-1] if after.notes else None,
                                 criteria_met=sum(c.status == "met" for c in after.done_criteria),
                                 criteria_total=len(after.done_criteria),
                                 pending_tool=after.pending_observation.tool if after.pending_observation else None,
                                 pending_reuse=after.pending_reuse_index is not None,
                                 next_action=after.next_action.action if after.next_action else None,
                                 no_progress_streak=after.no_progress_streak, stop_reason=after.stop_reason)
        logger.info("updated_state: node=%s step=%s status=%s observations=%s tool_results=%s notes=%s criteria=%s/%s calls=%s dispatch=%s stop=%s elapsed_ms=%.3f",
                    name, snapshot.step, snapshot.status, snapshot.observations,
                    snapshot.tool_results, snapshot.notes, snapshot.criteria_met, snapshot.criteria_total,
                    snapshot.tool_invocations, snapshot.tool_dispatch, snapshot.stop_reason, elapsed)
        return {**update, "state_trace": [*state.state_trace, snapshot]}
    return wrapped
