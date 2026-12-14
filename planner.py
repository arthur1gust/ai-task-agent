"""Offline rules or native LangChain model tool calling."""
import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass

from prompts import PLAN_SYSTEM, PLANNER_SYSTEM
from schemas import AgentState, NextAction, Plan
from tool_schemas import SearchOutput
from settings import groq_model_name

Planner = Callable[[str], NextAction]


def offline_planner(goal: str) -> NextAction:
    normalized = goal.casefold()
    if any(term in normalized for term in ("найди", "узнай", "поиск", "search")):
        query = re.sub(r"^\s*(?:найди\s+(?:информацию\s+о\s+)?|узнай\s+|поиск\s+|search\s+)", "", goal, flags=re.I).strip(' \"«»?.')
        return NextAction(action="search", instruction="Поиск по локальным документам.", tool_args={"query": query})
    if any(term in normalized for term in ("файл", "документ", ".txt", ".md", ".csv", "file")):
        match = re.search(r'[\w./\\:-]+\.(?:txt|md|csv)', goal, flags=re.I)
        if match:
            return NextAction(action="read_file", instruction="Прочитать локальный файл.", tool_args={"filename": match.group()})
        return NextAction(action="clarify", instruction="Укажи имя файла (.txt, .md, .csv).")
    if any(term in normalized for term in ("посчитай", "вычисли", "рассчитай", "calculate")):
        expression = re.sub(r"^\s*(?:посчитай|вычисли|рассчитай|calculate)\s*", "", goal, flags=re.I).strip().rstrip("?")
        return NextAction(action="calculate", instruction="Вычислить выражение.", tool_args={"expression": expression})
    return NextAction(action="clarify", instruction="Уточни задачу: вычисление, чтение файла или локальный поиск.")


@dataclass(frozen=True)
class WorkflowPlanner:
    make_plan: Callable[[str], Plan]
    choose_action: Callable[[AgentState, str], NextAction]


def offline_plan(goal: str) -> Plan:
    """Deterministic teaching fixture: explicit sequential clauses only."""
    parts = re.split(r"\s*[,;]?\s+затем\s+|\s*;\s*|\s*,?\s+then\s+", goal, flags=re.I)
    return Plan(steps=[part.strip() for part in parts if part.strip()])


def offline_choose_action(state: AgentState, step: str) -> NextAction:
    # This step depends on the actual search observation, not a hardcoded filename.
    if re.search(r"(?:найденн\w*\s+файл|found file)", step, flags=re.I):
        for obs in reversed(state.observations):
            if obs.ok and isinstance(obs.result, SearchOutput):
                if obs.result.matches:
                    return NextAction(action="read_file", instruction="Прочитать первый найденный файл.",
                                      tool_args={"filename": obs.result.matches[0].filename})
                break
        return NextAction(action="clarify", instruction="Поиск не вернул файл для чтения.")
    return offline_planner(step)


offline_workflow = WorkflowPlanner(offline_plan, offline_choose_action)


def create_live_planner() -> WorkflowPlanner:
    if not os.getenv("GROQ_API_KEY", "").strip():
        raise ValueError("GROQ_API_KEY не задан. Заполни .env или используй --offline.")
    from langchain_core.messages import HumanMessage, SystemMessage
    from langchain_groq import ChatGroq
    from tools import ACTION_TO_TOOL, TOOLS

    model = ChatGroq(model=groq_model_name(), temperature=0, timeout=30, max_retries=2)
    plan_model = model.with_structured_output(Plan, method="function_calling")
    bound = model.bind_tools(TOOLS, tool_choice="auto")
    names = {value: key for key, value in ACTION_TO_TOOL.items()}

    def make_plan(goal: str) -> Plan:
        response = plan_model.invoke([SystemMessage(content=PLAN_SYSTEM), HumanMessage(content=goal)])
        return Plan.model_validate(response)

    def choose_action(state: AgentState, step: str) -> NextAction:
        context = json.dumps({"goal": state.goal, "plan": state.plan,
                              "current_plan_step": step, "step_number": state.current_step + 1,
                              "observations": [o.model_dump(mode="json") for o in state.observations]},
                             ensure_ascii=False)
        response = bound.invoke([SystemMessage(content=PLANNER_SYSTEM), HumanMessage(content=context)])
        if response.invalid_tool_calls:
            raise ValueError("LLM вернула некорректный tool call.")
        if not response.tool_calls:
            return NextAction(action="clarify", instruction="Модель не выбрала инструмент для текущего шага. Уточни задачу или параметры.")
        if len(response.tool_calls) != 1:
            raise ValueError("Один шаг плана должен содержать ровно один tool call.")
        call = response.tool_calls[0]
        if call["name"] not in names:
            raise ValueError("LLM выбрала неизвестный инструмент.")
        return NextAction(action=names[call["name"]], instruction=f"Вызвать {call['name']}.",
                          tool_args=call["args"], tool_call_id=call.get("id"))
    return WorkflowPlanner(make_plan, choose_action)
