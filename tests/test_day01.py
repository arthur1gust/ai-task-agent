import unittest
from unittest.mock import Mock

from pydantic import ValidationError

from nodes import finalize, make_planning_node
from planner import offline_planner
from schemas import AgentState, NextAction


class StateAndNodeTests(unittest.TestCase):
    def test_blank_goal(self):
        with self.assertRaises(ValidationError):
            AgentState(goal="   ")

    def test_invalid_limit(self):
        with self.assertRaises(ValidationError):
            AgentState(goal="test", max_steps=0)

    def test_invalid_action(self):
        with self.assertRaises(ValidationError):
            NextAction(action="unknown", instruction="test")

    def test_independent_history(self):
        first, second = AgentState(goal="one"), AgentState(goal="two")
        first.history.append({"role": "user", "content": "one"})
        self.assertEqual(second.history, [])

    def test_planning_partial_update(self):
        state = AgentState(goal="Посчитай 2+2")
        update = make_planning_node(offline_planner)(state)
        self.assertEqual(update["current_step"], 1)
        self.assertEqual(update["next_action"].action, "calculate")
        self.assertEqual(state.current_step, 0)
        self.assertEqual(state.history, [])

    def test_step_limit_skips_planner(self):
        planner = Mock()
        state = AgentState(goal="test", current_step=1, max_steps=1)
        update = make_planning_node(planner)(state)
        planner.assert_not_called()
        self.assertEqual(update["status"], "limit_reached")
        result = AgentState.model_validate({**state.model_dump(), **update})
        self.assertIn("лимит", finalize(result)["final_answer"])

    def test_finalize_does_not_claim_execution(self):
        state = AgentState(goal="test", next_action=NextAction(action="search", instruction="Найти"), status="planned")
        self.assertIn("не вызван", finalize(state)["final_answer"])

    def test_three_offline_goals(self):
        for goal, action in [("Посчитай 2+2", "calculate"), ("Найди LangGraph", "search"), ("Прочитай файл report.txt", "read_file")]:
            with self.subTest(goal=goal):
                self.assertEqual(offline_planner(goal).action, action)


if __name__ == "__main__":
    unittest.main()
