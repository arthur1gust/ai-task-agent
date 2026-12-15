import importlib.util
import unittest
from unittest.mock import Mock

from pydantic import ValidationError

from nodes import (finalize, make_planning_node, observe, route_after_observation,
                   route_after_planning)
from planner import WorkflowPlanner, offline_plan, offline_workflow
from schemas import AgentState, Plan
from tool_schemas import Observation, SearchHit, SearchOutput, CalculatorOutput


def update_state(state, updates):
    return AgentState.model_validate({**state.model_dump(), **updates})


class PlanningTests(unittest.TestCase):
    def test_plan_validation(self):
        for steps in ([], ["  "], ["x" * 1501]):
            with self.subTest(steps=steps), self.assertRaises(ValidationError):
                Plan(steps=steps)

    def test_offline_plan_two_steps(self):
        plan = offline_plan("Найди LangGraph, затем прочитай найденный файл.")
        self.assertEqual(plan.steps, ["Найди LangGraph", "прочитай найденный файл."])
        self.assertEqual(len(offline_plan("Посчитай 2+2; затем посчитай 3*4").steps), 2)

    def test_observation_drives_next_action_and_plan_created_once(self):
        make_plan = Mock(return_value=Plan(steps=["Найди слово", "прочитай найденный файл"]))
        planner = WorkflowPlanner(make_plan, offline_workflow.choose_action)
        node = make_planning_node(planner)
        state = AgentState(goal="test")
        planned = update_state(state, node(state))
        self.assertEqual(route_after_planning(planned), "acting")
        self.assertEqual(planned.next_action.tool_args, {"query": "слово"})
        # Supply a controlled observation with a different filename: no hardcoded report.txt.
        result = SearchOutput(query="слово", matches=[SearchHit(filename="other.md", line=1, text="слово")])
        observed = update_state(planned, observe(planned.model_copy(update={"pending_observation":
                                  Observation(tool="text_search", ok=True, result=result)})))
        self.assertEqual(route_after_observation(observed), "planning")
        next_state = update_state(observed, node(observed))
        self.assertEqual(next_state.next_action.tool_args, {"filename": "other.md"})
        self.assertEqual(next_state.current_step, 2)
        self.assertEqual([e.event for e in next_state.trace], ["plan", "action", "observation", "action"])
        make_plan.assert_called_once_with("test")
        self.assertEqual(state.plan, [])

    def test_no_search_match_requests_clarification(self):
        state = AgentState(goal="test", observations=[Observation(tool="text_search", ok=True,
                           result=SearchOutput(query="missing", matches=[]))])
        action = offline_workflow.choose_action(state, "прочитай найденный файл")
        self.assertEqual(action.action, "clarify")

    def test_routing_stops_on_error_or_last_step(self):
        for status, step, expected in [("tool_error", 1, "finalize"), ("observed", 1, "planning"),
                                        ("observed", 2, "finalize")]:
            state = AgentState(goal="test", plan=["a", "b"], current_step=step, status=status)
            self.assertEqual(route_after_observation(state), expected)

    def test_final_answer_preserves_all_results_and_partial_limit(self):
        obs = [Observation(tool="calculator", ok=True, result=CalculatorOutput(expression="2+2", result=4)),
               Observation(tool="calculator", ok=True, result=CalculatorOutput(expression="3*4", result=12))]
        state = AgentState(goal="test", plan=["a", "b", "c"], observations=obs, current_step=2,
                           max_steps=2, status="limit_reached")
        result = finalize(state)
        self.assertIn("2+2 = 4", result["final_answer"])
        self.assertIn("3*4 = 12", result["final_answer"])
        self.assertIn("лимит", result["final_answer"])
        self.assertEqual(result["status"], "limit_reached")


HAS_DEPS = all(importlib.util.find_spec(name) for name in ("langgraph", "langchain_core"))


@unittest.skipUnless(HAS_DEPS, "Install requirements.txt for actual LangGraph integration")
class MultiStepGraphTests(unittest.TestCase):
    def setUp(self):
        from graph import build_graph, run_agent
        self.graph = build_graph(offline_workflow)
        self.run_agent = run_agent

    def test_dependent_search_then_read(self):
        state = self.run_agent(self.graph, "Найди LangGraph, затем прочитай найденный файл.")
        self.assertEqual(state.status, "completed")
        self.assertEqual(state.current_step, 2)
        self.assertEqual([o.tool for o in state.observations], ["text_search", "read_local_file"])
        self.assertEqual(state.observations[0].result.matches[0].filename, state.observations[1].result.filename)
        self.assertEqual([e.event for e in state.trace], ["plan", "action", "observation", "action", "observation", "stop"])
        self.assertEqual([e.step for e in state.trace], [0, 1, 1, 2, 2, 2])
        self.assertIn("report.txt:2", state.final_answer)
        self.assertIn("Файл report.txt", state.final_answer)

    def test_two_calculations_at_exact_step_limit(self):
        state = self.run_agent(self.graph, "Посчитай 2+2; затем посчитай 3*4", max_steps=2)
        self.assertEqual(state.status, "completed")
        self.assertEqual([o.result.result for o in state.observations], [4, 12])

    def test_limit_keeps_partial_result(self):
        state = self.run_agent(self.graph, "Посчитай 2+2; затем посчитай 3*4", max_steps=1)
        self.assertEqual(state.status, "limit_reached")
        self.assertEqual(state.current_step, 1)
        self.assertEqual(len(state.observations), 1)
        self.assertIn("2+2 = 4", state.final_answer)

    def test_error_stops_remaining_steps(self):
        state = self.run_agent(self.graph, "Посчитай 2+2; затем посчитай 1/0; затем посчитай 3*4")
        self.assertEqual(state.status, "tool_error")
        self.assertEqual(len(state.observations), 2)
        self.assertIn("2+2 = 4", state.final_answer)
        self.assertIn("ZeroDivisionError", state.final_answer)

    def test_no_match_does_not_invent_filename(self):
        state = self.run_agent(self.graph, "Найди missing-zz-123, затем прочитай найденный файл.")
        self.assertEqual(state.status, "needs_clarification")
        self.assertEqual(len(state.observations), 1)
        self.assertEqual(state.next_action.action, "clarify")

    def test_runs_have_independent_state(self):
        self.run_agent(self.graph, "Найди LangGraph, затем прочитай найденный файл.")
        state = self.run_agent(self.graph, "Посчитай 2+2")
        self.assertEqual(len(state.plan), 1)
        self.assertEqual(len(state.observations), 1)
        self.assertEqual(len(state.trace), 4)


if __name__ == "__main__":
    unittest.main()
