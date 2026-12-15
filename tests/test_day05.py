"""Guardrail unit checks (mock tool adapters) and actual graph integration."""
import importlib.util
import json
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from nodes import acting, finalize, make_planning_node, observe, route_after_observation, route_after_planning
from planner import WorkflowPlanner, offline_workflow
from schemas import AgentState, NextAction, Plan
from tool_impl import calculate, read_file, search_text


def apply(state, changes):
    return AgentState.model_validate({**state.model_dump(), **changes})


def node_fixture(goal, max_steps=5, planner=offline_workflow):
    """Isolated node/route test harness, not a replacement for LangGraph."""
    adapters = {}
    for name, fn in (("calculator", calculate), ("read_local_file", read_file), ("text_search", search_text)):
        adapter = Mock()
        adapter.invoke.side_effect = lambda args, fn=fn: fn(**args).model_dump_json()
        adapters[name] = adapter
    fake = types.ModuleType("tools")
    fake.ACTION_TO_TOOL = {"calculate": "calculator", "read_file": "read_local_file", "search": "text_search"}
    fake.TOOL_REGISTRY = adapters
    state = AgentState(goal=goal, max_steps=max_steps)
    plan = make_planning_node(planner)
    with patch.dict(sys.modules, {"tools": fake}):
        for _ in range(max_steps+1):
            state = apply(state, plan(state))
            if route_after_planning(state) == "finalize":
                break
            state = apply(state, acting(state))
            state = apply(state, observe(state))
            if route_after_observation(state) == "finalize":
                break
        else:
            raise AssertionError("Node fixture did not terminate")
        state = apply(state, finalize(state))
    return state, adapters


class GuardrailTests(unittest.TestCase):
    def test_all_demo_fixtures(self):
        cases = json.loads(Path(__file__).resolve().parents[1].joinpath("examples/guardrails.json").read_text(encoding="utf-8"))
        for case in cases:
            with self.subTest(case=case):
                state, adapters = node_fixture(case["goal"], case["max_steps"])
                self.assertEqual(state.stop_reason, case["expected_stop_reason"])
                self.assertEqual(state.trace[-1].event, "stop")
                self.assertIn(state.stop_reason, state.trace[-1].detail)
                self.assertLessEqual(state.current_step, state.max_steps)
                self.assertEqual(state.tool_invocations, sum(a.invoke.call_count for a in adapters.values()))
                self.assertIsNone(state.pending_observation)

    def test_exact_limit_is_completion(self):
        state, _ = node_fixture("Посчитай 2+2; затем посчитай 3*4", 2)
        self.assertEqual((state.status, state.stop_reason), ("completed", "plan_completed"))

    def test_limit_keeps_evidence(self):
        state, adapters = node_fixture("Посчитай 2+2; затем посчитай 3*4", 1)
        self.assertEqual(state.stop_reason, "step_limit")
        self.assertEqual(adapters["calculator"].invoke.call_count, 1)
        self.assertIn("2+2 = 4", state.final_answer)
        self.assertEqual([c.status for c in state.done_criteria], ["met", "pending"])

    def test_bad_arguments_never_invoke_tool(self):
        for args in ({}, {"expression": " "}, {"expression": 123}, {"expression": "2+2", "extra": True}):
            with self.subTest(args=args):
                planner = lambda _: NextAction(action="calculate", instruction="bad", tool_args=args)
                state, adapters = node_fixture("test", planner=planner)
                adapters["calculator"].invoke.assert_not_called()
                self.assertEqual(state.status, "tool_error")
                self.assertEqual(state.stop_reason, "bad_arguments")
                self.assertEqual(state.tool_invocations, 0)
                self.assertFalse(state.observations[0].ok)
                self.assertFalse(state.tool_results)

    def test_tool_exception_stops_remaining_steps(self):
        state, adapters = node_fixture("Посчитай 2+2; затем посчитай 1/0; затем посчитай 3*4")
        self.assertEqual(adapters["calculator"].invoke.call_count, 2)
        self.assertEqual(state.stop_reason, "tool_error")
        self.assertIn("ZeroDivisionError", state.final_answer)
        self.assertIn("2+2 = 4", state.final_answer)
        self.assertEqual([c.status for c in state.done_criteria], ["met", "failed", "pending"])

    def test_repeated_actions_no_new_evidence(self):
        state, adapters = node_fixture("Посчитай 2+2; затем посчитай 2+2; затем посчитай 2+2; затем посчитай 3*4")
        self.assertEqual((state.status, state.stop_reason), ("loop_detected", "no_progress"))
        self.assertEqual(state.current_step, 3)
        self.assertEqual(adapters["calculator"].invoke.call_count, 1)
        self.assertEqual(state.no_progress_streak, 2)
        self.assertEqual(state.done_criteria[-1].status, "pending")
        self.assertNotIn("3*4 = 12", state.final_answer)

    def test_alternating_cached_actions(self):
        goal = "; затем ".join("Посчитай " + e for e in ["2+2", "3*4", "2+2", "3*4", "5+5"])
        state, adapters = node_fixture(goal)
        self.assertEqual(state.stop_reason, "no_progress")
        self.assertEqual(state.current_step, 4)
        self.assertEqual(adapters["calculator"].invoke.call_count, 2)

    def test_single_reuse_is_not_loop_and_new_result_resets_streak(self):
        state, _ = node_fixture("Посчитай 2+2; затем посчитай 2+2; затем посчитай 3*4; затем посчитай 2+2; затем посчитай 5+5")
        self.assertEqual(state.stop_reason, "plan_completed")
        self.assertEqual(state.tool_invocations, 3)
        self.assertEqual(state.no_progress_streak, 0)

    def test_completed_plan_precedes_repeat_guard(self):
        state, _ = node_fixture("Посчитай 2+2; затем посчитай 2+2; затем посчитай 2+2", 3)
        self.assertEqual(state.stop_reason, "plan_completed")
        self.assertEqual(state.tool_invocations, 1)

    def test_planner_error_preserves_prior_results(self):
        def choose(state, step):
            if state.current_step:
                raise RuntimeError("provider unavailable")
            return offline_workflow.choose_action(state, step)
        planner = WorkflowPlanner(offline_workflow.make_plan, choose)
        state, _ = node_fixture("Посчитай 2+2; затем посчитай 3*4", planner=planner)
        self.assertEqual((state.status, state.stop_reason), ("planner_error", "planner_error"))
        self.assertIn("2+2 = 4", state.final_answer)
        self.assertEqual(state.tool_invocations, 1)

    def test_invalid_plan_stops_without_invocation(self):
        planner = WorkflowPlanner(lambda _: {"steps": []}, offline_workflow.choose_action)
        state, _ = node_fixture("test", planner=planner)
        self.assertEqual(state.stop_reason, "planner_error")
        self.assertEqual(state.tool_invocations, 0)

    def test_faulty_planner_repeats_action_on_different_steps(self):
        planner = WorkflowPlanner(lambda _: Plan(steps=["A", "B", "C", "D"]),
                                  lambda *_: NextAction(action="calculate", instruction="repeat", tool_args={"expression": "2+2"}))
        state, _ = node_fixture("test", planner=planner)
        self.assertEqual(state.stop_reason, "no_progress")
        self.assertEqual(state.current_step, 3)
        self.assertEqual(state.tool_invocations, 1)


HAS_DEPS = all(importlib.util.find_spec(n) for n in ("langgraph", "langchain_core"))


@unittest.skipUnless(HAS_DEPS, "Install requirements.txt for actual LangGraph integration")
class GuardrailGraphTests(unittest.TestCase):
    def test_demo_cases_real_graph(self):
        from graph import build_graph, run_agent
        graph = build_graph(offline_workflow)
        cases = json.loads(Path(__file__).resolve().parents[1].joinpath("examples/guardrails.json").read_text(encoding="utf-8"))
        for case in cases:
            with self.subTest(case=case):
                state = run_agent(graph, case["goal"], case["max_steps"])
                self.assertEqual(state.stop_reason, case["expected_stop_reason"])
                self.assertEqual(state.trace[-1].event, "stop")
                self.assertEqual(state.state_trace[-1].stop_reason, state.stop_reason)
                self.assertEqual(state.state_trace[-1].node, "finalize")

    def test_faulty_planner_stops_real_graph(self):
        from graph import build_graph, run_agent
        from tools import TOOL_REGISTRY
        planner = WorkflowPlanner(lambda _: Plan(steps=["A", "B", "C", "D"]),
                                  lambda *_: NextAction(action="calculate", instruction="repeat", tool_args={"expression": "2+2"}))
        spy = Mock(wraps=TOOL_REGISTRY["calculator"])
        with patch.dict(TOOL_REGISTRY, {"calculator": spy}):
            state = run_agent(build_graph(planner), "test")
        self.assertEqual(state.status, "loop_detected")
        self.assertEqual(state.current_step, 3)
        self.assertEqual(spy.invoke.call_count, 1)

    def test_bad_arguments_no_real_invocation(self):
        from graph import build_graph, run_agent
        from tools import TOOL_REGISTRY
        spy = Mock(wraps=TOOL_REGISTRY["calculator"])
        with patch.dict(TOOL_REGISTRY, {"calculator": spy}):
            state = run_agent(build_graph(lambda _: NextAction(action="calculate", instruction="bad")), "test")
        spy.invoke.assert_not_called()
        self.assertEqual(state.stop_reason, "bad_arguments")
        self.assertEqual(state.tool_invocations, 0)

    def test_planner_failure_real_graph(self):
        from graph import build_graph, run_agent
        planner = Mock(side_effect=RuntimeError("provider down"))
        state = run_agent(build_graph(planner), "test")
        self.assertEqual(state.stop_reason, "planner_error")
        self.assertEqual(state.state_trace[-1].node, "finalize")


if __name__ == "__main__":
    unittest.main()
