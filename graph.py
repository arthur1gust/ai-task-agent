"""LangGraph execution flow for the final mini-product: bounded execution with native LangSmith metadata."""
from uuid import UUID, uuid4

from langgraph.graph import END, START, StateGraph

from nodes import acting, finalize, make_planning_node, observe, route_after_planning, route_after_observation
from planner import Planner, WorkflowPlanner
from schemas import AgentState
from memory import with_snapshot


def build_graph(planner: Planner | WorkflowPlanner):
    builder = StateGraph(AgentState)
    builder.add_node("planning", with_snapshot("planning", make_planning_node(planner)))
    builder.add_node("acting", with_snapshot("acting", acting))
    builder.add_node("observation", with_snapshot("observation", observe))
    builder.add_node("finalize", with_snapshot("finalize", finalize))
    builder.add_edge(START, "planning")
    builder.add_conditional_edges("planning", route_after_planning, {"acting": "acting", "finalize": "finalize"})
    builder.add_edge("acting", "observation")
    builder.add_conditional_edges("observation", route_after_observation, {"planning": "planning", "finalize": "finalize"})
    builder.add_edge("finalize", END)
    return builder.compile()


def initial_state(goal: str, max_steps: int = 5) -> AgentState:
    state = AgentState(goal=goal, max_steps=max_steps)
    return state.model_copy(update={"history": [{"role": "user", "content": state.goal}]})


def run_agent(graph, goal: str, max_steps: int = 5, *, run_id: UUID | None = None,
              mode: str = "unspecified", scenario: str = "custom") -> AgentState:
    state = initial_state(goal, max_steps)
    run_id = run_id or uuid4()
    result = graph.invoke(state.model_dump(), config={
        "run_name": "ai-task-agent", "run_id": run_id,
        "tags": ["agents", "day07", mode],
        "metadata": {"agent_run_id": str(run_id), "mode": mode, "scenario": scenario},
        "recursion_limit": 3 * max_steps + 5,
    })
    return AgentState.model_validate(result)
