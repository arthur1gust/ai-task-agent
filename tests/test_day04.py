"""Day 4 unit tests plus optional real LangGraph integration (no API key)."""
import importlib.util
import json
import sys
import types
import unittest
from unittest.mock import Mock, patch

from memory import action_key, planning_memory, with_snapshot, MAX_NOTES
from nodes import acting, finalize, make_planning_node, observe
from planner import offline_workflow
from schemas import AgentState, NextAction
from tool_impl import calculate
from tool_schemas import CalculatorOutput, FileOutput, Observation, SearchOutput, SearchHit


def update(state, changes):
    return AgentState.model_validate({**state.model_dump(), **changes})


class MemoryTests(unittest.TestCase):
    def test_independent_memory(self):
        a, b = AgentState(goal="a"), AgentState(goal="b")
        a.notes.append("fact")
        self.assertFalse(b.notes or b.tool_results or b.done_criteria or b.state_trace)

    def test_key_uses_validated_defaults(self):
        def action(args):
            return NextAction(action="search", instruction="search", tool_args=args)
        self.assertEqual(action_key(action({"query": "word"})), action_key(action({"max_results": 5, "query": "word"})))
        self.assertNotEqual(action_key(action({"query": "word"})), action_key(action({"query": "other"})))
        self.assertIsNone(action_key(action({"query": "word", "max_results": 99})))

    def test_reuse_prevents_actual_invoke_and_updates_criteria(self):
        # Isolated unit test: mocked tool adapter, real calculator implementation.
        tool = Mock()
        tool.invoke.side_effect = lambda args: calculate(**args).model_dump_json()
        fake = types.ModuleType("tools")
        fake.ACTION_TO_TOOL = {"calculate": "calculator"}
        fake.TOOL_REGISTRY = {"calculator": tool}
        state = AgentState(goal="Посчитай 2+2; затем посчитай 2+2; затем посчитай 3*4")
        plan = with_snapshot("planning", make_planning_node(offline_workflow))
        actor = with_snapshot("acting", acting)
        updater = with_snapshot("observation", observe)
        with patch.dict(sys.modules, {"tools": fake}):
            for _ in range(3):
                for node in (plan, actor, updater):
                    state = update(state, node(state))
        state = update(state, with_snapshot("finalize", finalize)(state))
        self.assertEqual(tool.invoke.call_count, 2)
        self.assertEqual(len(state.observations), 2)
        self.assertEqual(len(state.tool_results), 2)
        self.assertEqual([c.reused for c in state.done_criteria], [False, True, False])
        self.assertEqual([c.observation_index for c in state.done_criteria], [0, 0, 1])
        self.assertTrue(all(c.status == "met" for c in state.done_criteria))
        self.assertEqual(state.status, "completed")
        self.assertEqual(len(state.state_trace), 10)
        self.assertTrue(state.state_trace[4].pending_reuse)
        self.assertIn("результат из памяти", state.final_answer)
        self.assertIn("3*4 = 12", state.final_answer)
        self.assertEqual(sum(e.event == "reuse" for e in state.trace), 1)

    def test_notes_and_context_are_bounded_full_evidence_preserved(self):
        state = AgentState(goal="test")
        for i in range(1, 11):
            action = NextAction(action="read_file", instruction="read", tool_args={"filename": f"{i}.txt"})
            obs = Observation(tool="read_local_file", ok=True, result=FileOutput(filename=f"{i}.txt", content="x"*12000, truncated=False))
            state = state.model_copy(update={"current_step": i, "max_steps": 20, "next_action": action, "pending_observation": obs})
            state = update(state, observe(state))
        context = planning_memory(state)
        self.assertEqual(len(state.notes), MAX_NOTES)
        self.assertTrue(all(len(note) <= 300 for note in state.notes))
        self.assertEqual(len(context["tool_results"]), 6)
        self.assertEqual(context["omitted_results"], 4)
        self.assertTrue(all(len(r["result"]["excerpt"]) <= 500 for r in context["tool_results"]))
        self.assertNotIn("x"*501, json.dumps(context))
        self.assertEqual(len(state.observations[0].result.content), 12000)
        self.assertEqual(len(state.tool_results), 10)

    def test_error_is_not_cached(self):
        state = AgentState(goal="Посчитай 1/0")
        state = update(state, make_planning_node(offline_workflow)(state))
        state = update(state, observe(state.model_copy(update={"pending_observation": Observation(tool="calculator", ok=False, error="ZeroDivisionError")})))
        self.assertFalse(state.tool_results)
        self.assertEqual(state.done_criteria[0].status, "failed")
        self.assertEqual(state.status, "tool_error")

    def test_latest_search_reference_affects_next_action(self):
        state = AgentState(goal="Найди слово, затем прочитай найденный файл")
        state = update(state, make_planning_node(offline_workflow)(state))
        obs = Observation(tool="text_search", ok=True, result=SearchOutput(query="слово", matches=[SearchHit(filename="different.txt", line=1, text="слово")]))
        state = update(state, observe(state.model_copy(update={"pending_observation": obs})))
        self.assertEqual(offline_workflow.choose_action(state, "прочитай найденный файл").tool_args, {"filename": "different.txt"})
        self.assertEqual(next(iter(state.tool_results.values())).observation_index, 0)
        self.assertEqual(planning_memory(state)["tool_results"][0]["result"]["matches"][0]["filename"], "different.txt")

    def test_latest_search_kept_after_many_results(self):
        state = AgentState(goal="test", max_steps=20)
        action = NextAction(action="search", instruction="find", tool_args={"query": "word"})
        obs = Observation(tool="text_search", ok=True, result=SearchOutput(query="word", matches=[SearchHit(filename="a.txt", line=1, text="word")]))
        state = update(state, observe(state.model_copy(update={"current_step": 1, "next_action": action, "pending_observation": obs})))
        for i in range(2, 10):
            action = NextAction(action="calculate", instruction="calc", tool_args={"expression": f"{i}+1"})
            obs = Observation(tool="calculator", ok=True, result=CalculatorOutput(expression=f"{i}+1", result=i+1))
            state = update(state, observe(state.model_copy(update={"current_step": i, "next_action": action, "pending_observation": obs})))
        results = planning_memory(state)["tool_results"]
        self.assertEqual(len(results), 6)
        self.assertEqual(results[-1]["tool"], "text_search")
        self.assertEqual(offline_workflow.choose_action(state, "прочитай найденный файл").tool_args, {"filename": "a.txt"})


HAS_DEPS = all(importlib.util.find_spec(name) for name in ("langgraph", "langchain_core"))


@unittest.skipUnless(HAS_DEPS, "Install requirements.txt for actual LangGraph integration")
class MemoryGraphTests(unittest.TestCase):
    def setUp(self):
        from graph import build_graph, run_agent
        self.graph = build_graph(offline_workflow)
        self.run_agent = run_agent

    def test_repeat_skipped_real_graph(self):
        from tools import TOOL_REGISTRY
        # Spy on the real adapter with a wrapping mock; registry replacement avoids Pydantic assignment.
        original = TOOL_REGISTRY["calculator"]
        spy = Mock(wraps=original)
        with patch.dict(TOOL_REGISTRY, {"calculator": spy}):
            state = self.run_agent(self.graph, "Посчитай 2+2; затем посчитай 2+2; затем посчитай 3*4")
        self.assertEqual(spy.invoke.call_count, 2)
        self.assertEqual(state.status, "completed")
        self.assertEqual(len(state.observations), 2)
        self.assertEqual(len(state.state_trace), 10)
        self.assertEqual(state.state_trace[-1].criteria_met, 3)
        self.assertTrue(state.done_criteria[1].reused)

    def test_dependent_search_snapshots(self):
        state = self.run_agent(self.graph, "Найди LangGraph, затем прочитай найденный файл.")
        self.assertEqual(state.status, "completed")
        self.assertEqual([s.node for s in state.state_trace], ["planning", "acting", "observation", "planning", "acting", "observation", "finalize"])
        self.assertEqual([s.observations for s in state.state_trace], [0, 0, 1, 1, 1, 2, 2])
        self.assertEqual(state.done_criteria[-1].status, "met")
        self.assertEqual(state.observations[0].result.matches[0].filename, state.observations[1].result.filename)

    def test_limit_preserves_unmet_criteria(self):
        state = self.run_agent(self.graph, "Посчитай 2+2; затем посчитай 3*4", max_steps=1)
        self.assertEqual(state.status, "limit_reached")
        self.assertEqual([c.status for c in state.done_criteria], ["met", "pending"])
        self.assertEqual(state.state_trace[-1].criteria_met, 1)

    def test_cache_is_per_run(self):
        for _ in range(2):
            state = self.run_agent(self.graph, "Посчитай 2+2")
            self.assertEqual(len(state.observations), 1)
            self.assertFalse(state.done_criteria[0].reused)


if __name__ == "__main__":
    unittest.main()
