"""Deterministic stopping policy. No additional LLM call is needed."""
from schemas import AgentState, StopReason

MAX_NO_PROGRESS = 2

REASON_TEXT = {
    "plan_completed": "Все шаги плана выполнены.",
    "step_limit": "Достигнут лимит шагов. Новое действие не запланировано.",
    "tool_error": "Инструмент завершился ошибкой. Дальнейшие шаги отменены.",
    "bad_arguments": "Некорректные аргументы инструмента. Вызов отклонён.",
    "no_progress": "Повторяющиеся действия без новых результатов. Цикл остановлен.",
    "clarification_required": "Необходимо уточнение задачи или параметров.",
    "planner_error": "Ошибка планирования. Выполнение остановлено.",
    "incomplete_plan": "Не все шаги плана выполнены.",
}


def stop_after_observation(state: AgentState) -> StopReason | None:
    """Error > completed plan > budget > repeated cached evidence.

    Two consecutive cache hits with remaining work are a conservative
    no-new-evidence heuristic, including alternating cached actions.
    A single cache hit is normal; completing the plan takes precedence.
    """
    if state.status == "tool_error":
        return state.stop_reason or "tool_error"
    if state.status != "observed":
        return None
    if state.current_step >= len(state.plan):
        if state.done_criteria and any(c.status != "met" for c in state.done_criteria):
            return "incomplete_plan"
        return "plan_completed"
    if state.current_step >= state.max_steps:
        return "step_limit"
    if state.no_progress_streak >= MAX_NO_PROGRESS:
        return "no_progress"
    return None
