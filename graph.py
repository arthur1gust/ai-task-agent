"""LangGraph execution flow for Day 3: sequential plan execution."""
from langgraph.graph import END, START, StateGraph

from nodes import acting, finalize, make_planning_node, observe, route_after_planning, route_after_observation
from planner import Planner, WorkflowPlanner
from schemas import AgentState


def build_graph(planner: Planner | WorkflowPlanner):
    builder = StateGraph(AgentState)
    builder.add_node("planning", make_planning_node(planner))
    builder.add_node("acting", acting)
    builder.add_node("observation", observe)
    builder.add_node("finalize", finalize)
    builder.add_edge(START, "planning")
    builder.add_conditional_edges("planning", route_after_planning, {"acting": "acting", "finalize": "finalize"})
    builder.add_edge("acting", "observation")
    builder.add_conditional_edges("observation", route_after_observation, {"planning": "planning", "finalize": "finalize"})
    builder.add_edge("finalize", END)
    return builder.compile()


def initial_state(goal: str, max_steps: int = 5) -> AgentState:
    state = AgentState(goal=goal, max_steps=max_steps)
    return state.model_copy(update={"history": [{"role": "user", "content": state.goal}]})


def run_agent(graph, goal: str, max_steps: int = 5) -> AgentState:
    state = initial_state(goal, max_steps)
    result = graph.invoke(state.model_dump(), config={"run_name": "agents-day03", "recursion_limit": 3 * max_steps + 5})
    return AgentState.model_validate(result)
