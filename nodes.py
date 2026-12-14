"""LangGraph nodes return partial state updates, not in-place mutations."""
import json
import logging

from planner import Planner, WorkflowPlanner
from schemas import AgentState, NextAction, Plan, TraceEvent
from tool_schemas import CalculatorOutput, FileOutput, SearchOutput, Observation

logger = logging.getLogger(__name__)
OUTPUTS = {"calculator": CalculatorOutput, "read_local_file": FileOutput, "text_search": SearchOutput}


def make_planning_node(planner: Planner | WorkflowPlanner):
    def planning(state: AgentState) -> dict:
        if state.current_step >= state.max_steps:
            logger.info("planning: step limit reached")
            return {"status": "limit_reached", "next_action": None}
        trace = list(state.trace)
        plan = state.plan
        if not plan:
            plan = (Plan.model_validate(planner.make_plan(state.goal)).steps
                    if isinstance(planner, WorkflowPlanner) else [state.goal])
            trace.append(TraceEvent(event="plan", step=0, detail=json.dumps(plan, ensure_ascii=False)))
            logger.info("plan: %s", plan)
        if state.current_step >= len(plan):
            raise RuntimeError("No remaining plan step")
        task = plan[state.current_step]
        context = state.model_copy(update={"plan": plan})
        action = NextAction.model_validate(planner.choose_action(context, task)
                                           if isinstance(planner, WorkflowPlanner) else planner(task))
        step = state.current_step + 1
        detail = f"{action.action}: {action.instruction}; args={json.dumps(action.tool_args, ensure_ascii=False)}"
        trace.append(TraceEvent(event="action", step=step, detail=detail))
        logger.info("planning: step=%s/%s action=%s", step, state.max_steps, detail)
        return {"plan": plan, "trace": trace, "next_action": action, "current_step": step, "status": "planned",
                "history": [*state.history, {"role": "assistant", "content": f"{action.action}: {action.instruction}"}]}
    return planning


def route_after_planning(state: AgentState) -> str:
    if state.status == "limit_reached" or state.next_action is None or state.next_action.action == "clarify":
        return "finalize"
    return "acting"


def acting(state: AgentState) -> dict:
    from tools import TOOL_REGISTRY, ACTION_TO_TOOL
    if state.next_action is None:
        raise RuntimeError("Acting requires a planned action")
    name = ACTION_TO_TOOL[state.next_action.action]
    selected = TOOL_REGISTRY[name]
    logger.info("tool_call: tool=%s args=%r", name, state.next_action.tool_args)
    try:
        raw = selected.invoke(state.next_action.tool_args)
        output = OUTPUTS[name].model_validate_json(raw)
        observation = Observation(tool=name, ok=True, result=output)
    except Exception as exc:
        observation = Observation(tool=name, ok=False, error=f"{type(exc).__name__}: {exc}")
    logger.info("tool_result: tool=%s ok=%s result=%s", name, observation.ok,
                observation.model_dump_json()[:500])
    return {"pending_observation": observation}


def observe(state: AgentState) -> dict:
    observation = state.pending_observation
    if observation is None:
        raise RuntimeError("Observation requires a tool result")
    logger.info("observation: tool=%s ok=%s", observation.tool, observation.ok)
    return {"observations": [*state.observations, observation], "pending_observation": None,
            "history": [*state.history, {"role": "tool", "content": observation.model_dump_json()}],
            "trace": [*state.trace, TraceEvent(event="observation", step=state.current_step, detail=observation.model_dump_json())],
            "status": "observed" if observation.ok else "tool_error"}


def route_after_observation(state: AgentState) -> str:
    if state.status == "observed" and state.current_step < len(state.plan):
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
    results = [render_observation(obs) for obs in state.observations]
    if status == "limit_reached":
        reason = "Достигнут лимит шагов. Новое действие не запланировано."
    elif state.next_action and state.next_action.action == "clarify":
        reason, status = state.next_action.instruction, "needs_clarification"
    elif state.observations:
        status = "completed" if all(o.ok for o in state.observations) else "tool_error"
        reason = ""
    else:
        reason = "Инструмент не вызван; результат отсутствует."
    if len(results) > 1 or (results and reason):
        answer = "\n\n".join(f"Шаг {i}: {text}" for i, text in enumerate(results, 1))
    else:
        answer = results[0] if results else ""
    if reason:
        answer = f"{answer}\n\n{reason}" if answer else reason
    logger.info("finalize: status=%s", status)
    return {"final_answer": answer, "status": status}
