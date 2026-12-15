"""LangGraph nodes return partial state updates, not in-place mutations."""
import json
import logging

from pydantic import ValidationError
from guardrails import REASON_TEXT, stop_after_observation

from planner import Planner, WorkflowPlanner
from schemas import AgentState, NextAction, Plan, TraceEvent, DoneCriterion, ToolResultRef
from memory import action_key, add_history, compact_result, summarize, clip, MAX_NOTES, NOTE_CHARS, INPUTS
from tool_schemas import CalculatorOutput, FileOutput, SearchOutput, Observation

logger = logging.getLogger(__name__)
OUTPUTS = {"calculator": CalculatorOutput, "read_local_file": FileOutput, "text_search": SearchOutput}


def make_planning_node(planner: Planner | WorkflowPlanner):
    def planning(state: AgentState) -> dict:
        if state.current_step >= state.max_steps:
            logger.info("planning: step limit reached")
            return {"status": "limit_reached", "next_action": None, "stop_reason": "step_limit"}
        trace = list(state.trace)
        plan = state.plan
        criteria = state.done_criteria
        try:
            if not plan:
                plan = (Plan.model_validate(planner.make_plan(state.goal)).steps
                        if isinstance(planner, WorkflowPlanner) else [state.goal])
                criteria = [DoneCriterion(step=i, requirement=task) for i, task in enumerate(plan, 1)]
                trace.append(TraceEvent(event="plan", step=0, detail=json.dumps(plan, ensure_ascii=False)))
                logger.info("plan: %s", plan)
            if state.current_step >= len(plan):
                raise RuntimeError("No remaining plan step")
            task = plan[state.current_step]
            context = state.model_copy(update={"plan": plan, "done_criteria": criteria})
            action = NextAction.model_validate(planner.choose_action(context, task)
                                               if isinstance(planner, WorkflowPlanner) else planner(task))
        except Exception as exc:
            # No silent fallback: provider errors or invalid planner responses stop the run.
            # Avoid logging provider response bodies, which may contain sensitive data.
            detail = type(exc).__name__
            logger.warning("planning_error: %s", detail)
            return {"plan": plan, "done_criteria": criteria, "trace": trace,
                    "status": "planner_error", "next_action": None,
                    "stop_reason": "planner_error", "stop_detail": detail}
        step = state.current_step + 1
        detail = f"{action.action}: {action.instruction}; args={json.dumps(action.tool_args, ensure_ascii=False)}"
        trace.append(TraceEvent(event="action", step=step, detail=detail))
        logger.info("planning: step=%s/%s action=%s", step, state.max_steps, detail)
        return {"plan": plan, "done_criteria": criteria, "trace": trace, "next_action": action, "current_step": step, "status": "planned",
                "history": add_history(state, "assistant", f"{action.action}: {action.instruction}")}
    return planning


def route_after_planning(state: AgentState) -> str:
    if state.status != "planned" or state.next_action is None or state.next_action.action == "clarify":
        return "finalize"
    return "acting"


def acting(state: AgentState) -> dict:
    from tools import TOOL_REGISTRY, ACTION_TO_TOOL
    if state.next_action is None:
        raise RuntimeError("Acting requires a planned action")
    name = ACTION_TO_TOOL[state.next_action.action]
    # Validate before cache lookup and before any tool invocation.
    try:
        args = INPUTS[state.next_action.action][1].model_validate(state.next_action.tool_args).model_dump(mode="json")
    except ValidationError as exc:
        detail = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors(include_input=False, include_url=False))
        logger.warning("bad_arguments: tool=%s %s", name, detail)
        return {"pending_observation": Observation(tool=name, ok=False, error="ValidationError: " + clip(detail, 1000)),
                "pending_reuse_index": None, "stop_reason": "bad_arguments"}
    key = action_key(state.next_action)
    ref = state.tool_results.get(key) if key is not None else None
    if ref is not None and ref.observation_index < len(state.observations):
        previous = state.observations[ref.observation_index]
        if previous.ok and previous.tool == name:
            logger.info("tool_reuse: tool=%s observation=%s; no new invocation", name, ref.observation_index)
            return {"pending_observation": previous, "pending_reuse_index": ref.observation_index}
    logger.info("tool_call: tool=%s args=%r", name, args)
    count = state.tool_invocations
    try:
        selected = TOOL_REGISTRY[name]
        count += 1
        raw = selected.invoke(args)
        output = OUTPUTS[name].model_validate_json(raw)
        observation = Observation(tool=name, ok=True, result=output)
    except Exception as exc:
        observation = Observation(tool=name, ok=False, error=f"{type(exc).__name__}: {exc}")
    logger.info("tool_result: tool=%s ok=%s result=%s", name, observation.ok,
                observation.model_dump_json()[:500])
    return {"pending_observation": observation, "pending_reuse_index": None,
            "stop_reason": None if observation.ok else "tool_error", "tool_invocations": count}


def observe(state: AgentState) -> dict:
    observation = state.pending_observation
    if observation is None:
        raise RuntimeError("Observation requires a tool result")
    reused = state.pending_reuse_index is not None
    index = state.pending_reuse_index if reused else len(state.observations)
    observations = list(state.observations) if reused else [*state.observations, observation]
    summary = summarize(observation)
    results = dict(state.tool_results)
    key = action_key(state.next_action)
    if observation.ok and key is not None:
        results[key] = ToolResultRef(tool=observation.tool, observation_index=index,
                                     summary=summary, last_used_step=state.current_step)
    note = clip(f"Шаг {state.current_step}: " + ("[reuse] " if reused else "") + summary, NOTE_CHARS)
    criteria = [c.model_copy(update={"status": "met" if observation.ok else "failed",
                                     "observation_index": index, "reused": reused})
                if c.step == state.current_step else c for c in state.done_criteria]
    trace = list(state.trace)
    if reused:
        trace.append(TraceEvent(event="reuse", step=state.current_step, detail=f"{observation.tool}: observation[{index}]; вызов пропущен"))
    trace.append(TraceEvent(event="observation", step=state.current_step,
                            detail=json.dumps(compact_result(observation), ensure_ascii=False)))
    logger.info("observation: tool=%s ok=%s reused=%s notes=%s criteria=%s/%s",
                observation.tool, observation.ok, reused, min(len(state.notes)+1, MAX_NOTES),
                sum(c.status == "met" for c in criteria), len(criteria))
    streak = state.no_progress_streak + 1 if reused else 0
    update = {"observations": observations, "pending_observation": None, "pending_reuse_index": None,
            "tool_results": results, "notes": [*state.notes, note][-MAX_NOTES:], "done_criteria": criteria,
            "history": add_history(state, "tool", note), "trace": trace,
            "status": "observed" if observation.ok else "tool_error",
            "no_progress_streak": streak}
    after = state.model_copy(update=update)
    reason = stop_after_observation(after)
    if reason is not None:
        update["stop_reason"] = reason
        if reason == "no_progress":
            update["status"] = "loop_detected"
            update["stop_detail"] = f"consecutive_cached_steps={streak}"
        elif reason == "step_limit":
            update["status"] = "limit_reached"
        elif reason == "incomplete_plan":
            update["status"] = "needs_clarification"
    logger.info("guardrail: no_progress_streak=%s stop_reason=%s", streak, reason)
    return update


def route_after_observation(state: AgentState) -> str:
    if state.status == "observed" and state.stop_reason is None and state.current_step < len(state.plan):
        return "planning"
    return "finalize"


def render_observation(obs: Observation) -> str:
    if not obs.ok:
        return f"Ошибка инструмента {obs.tool}: {obs.error}"
    if isinstance(obs.result, CalculatorOutput):
        return f"{obs.result.expression} = {obs.result.result}"
    if isinstance(obs.result, FileOutput):
        answer = f"Файл {obs.result.filename}:\n{obs.result.content}"
        if obs.result.truncated:
            answer += "\n[Вывод ограничен 12 000 символами.]"
        return answer
    if isinstance(obs.result, SearchOutput):
        answer = f"Локальный поиск: {obs.result.query}\n"
        answer += "\n".join(f"{h.filename}:{h.line}: {h.text}" for h in obs.result.matches) or "Совпадений не найдено."
        if obs.result.skipped_files:
            answer += f"\nПропущено недоступных файлов: {obs.result.skipped_files}."
        return answer
    raise RuntimeError("Unknown observation result")


def finalize(state: AgentState) -> dict:
    status = state.status
    if state.done_criteria:
        results = [render_observation(state.observations[c.observation_index])
                   + ("\n[Повторный вызов не нужен: результат из памяти.]" if c.reused else "")
                   for c in state.done_criteria if c.observation_index is not None]
    else:
        results = [render_observation(obs) for obs in state.observations]
    code = state.stop_reason
    detail = state.stop_detail
    if status == "limit_reached":
        code = "step_limit"
    elif status == "loop_detected":
        code = "no_progress"
    elif status == "planner_error":
        code = "planner_error"
    elif status == "tool_error" or any(not o.ok for o in state.observations):
        status = "tool_error"
        code = code if code in ("bad_arguments", "tool_error") else "tool_error"
    elif state.next_action and state.next_action.action == "clarify":
        code, status = "clarification_required", "needs_clarification"
        detail = state.next_action.instruction
    elif (state.observations and (not state.plan or state.current_step >= len(state.plan))
          and (not state.done_criteria or all(c.status == "met" for c in state.done_criteria))):
        code, status = "plan_completed", "completed"
    else:
        code, status = "incomplete_plan", "needs_clarification"
        if not state.observations:
            detail = "Инструмент не вызван; результат отсутствует."
    reason = "" if code == "plan_completed" else REASON_TEXT[code]
    if detail:
        reason = f"{reason} {detail}".strip()
    if len(results) > 1 or (results and reason):
        answer = "\n\n".join(f"Шаг {i}: {text}" for i, text in enumerate(results, 1))
    else:
        answer = results[0] if results else ""
    if reason:
        answer = f"{answer}\n\n{reason}" if answer else reason
    trace = [*state.trace, TraceEvent(event="stop", step=state.current_step,
                                     detail=f"{code}: {REASON_TEXT[code]}" + (f" {detail}" if detail else ""))]
    logger.info("finalize: status=%s stop_reason=%s detail=%s", status, code, detail or REASON_TEXT[code])
    return {"final_answer": answer, "status": status, "stop_reason": code, "stop_detail": detail, "trace": trace}
