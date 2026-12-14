import importlib.util
import unittest
from unittest.mock import Mock

from planner import offline_planner
from schemas import AgentState

HAS_DEPS = all(importlib.util.find_spec(name) for name in ("langgraph", "langchain_core"))


@unittest.skipUnless(HAS_DEPS, "Install requirements.txt to run actual LangGraph integration")
class GraphIntegrationTests(unittest.TestCase):
    def setUp(self):
        from graph import build_graph, run_agent
        self.graph = build_graph(offline_planner)
        self.run_agent = run_agent

    def test_three_goals_through_real_graph(self):
        cases = [("Посчитай 2+2", "calculator", "4"),
                 ("Найди LangGraph", "text_search", "report.txt:2"),
                 ("Прочитай файл report.txt", "read_local_file", "Отчёт")]
        for goal, name, expected in cases:
            with self.subTest(goal=goal):
                state = self.run_agent(self.graph, goal)
                self.assertEqual(state.current_step, 1)
                self.assertEqual(state.status, "completed")
                self.assertEqual(len(state.observations), 1)
                self.assertEqual(state.observations[0].tool, name)
                self.assertTrue(state.observations[0].ok)
                self.assertIsNone(state.pending_observation)
                self.assertEqual(state.history[-1]["role"], "tool")
                self.assertIn(expected, state.final_answer)

    def test_step_limit_through_graph(self):
        from graph import build_graph
        planner = Mock()
        result = build_graph(planner).invoke(AgentState(goal="test", current_step=1, max_steps=1).model_dump())
        state = AgentState.model_validate(result)
        planner.assert_not_called()
        self.assertEqual(state.current_step, 1)
        self.assertEqual(state.status, "limit_reached")
        self.assertFalse(state.observations)

    def test_graph_has_all_nodes(self):
        self.assertTrue({"planning", "acting", "observation", "finalize"}.issubset(self.graph.get_graph().nodes))

    def test_tool_error_is_observation(self):
        state = self.run_agent(self.graph, "Посчитай 1 / 0")
        self.assertEqual(state.status, "tool_error")
        self.assertFalse(state.observations[0].ok)
        self.assertIn("ZeroDivisionError", state.final_answer)

    def test_clarify_skips_tool(self):
        state = self.run_agent(self.graph, "Привет")
        self.assertEqual(state.status, "needs_clarification")
        self.assertFalse(state.observations)

    def test_bad_tool_args_are_observation(self):
        from graph import build_graph
        from schemas import NextAction
        graph = build_graph(lambda _: NextAction(action="calculate", instruction="bad", tool_args={}))
        state = self.run_agent(graph, "Посчитай 2+2")
        self.assertEqual(state.status, "tool_error")
        self.assertFalse(state.observations[0].ok)


if __name__ == "__main__":
    unittest.main()
