import importlib.util
import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

from nodes import finalize, observe
from planner import offline_planner
from schemas import AgentState
from tool_impl import calculate, read_file, search_text
from tool_schemas import CalculatorInput, CalculatorOutput, SearchInput, Observation


class ToolLogicTests(unittest.TestCase):
    def test_calculator(self):
        self.assertEqual(calculate("1250 + 875").result, 2125)
        self.assertEqual(calculate("(2 + 3) * -4").result, -20)
        self.assertEqual(calculate("7 / 2").result, 3.5)

    def test_calculator_rejects_code_and_large_numbers(self):
        for expr in ('__import__("os")', '2 ** 1000', 'True + 1', '1000000000000000 * 2'):
            with self.subTest(expr=expr), self.assertRaises(ValueError):
                calculate(expr)

    def test_division_by_zero(self):
        with self.assertRaises(ZeroDivisionError):
            calculate("1 / 0")

    def test_input_validation(self):
        with self.assertRaises(ValidationError):
            CalculatorInput(expression="   ")
        with self.assertRaises(ValidationError):
            SearchInput(query="test", max_results=21)

    def test_read_file(self):
        result = read_file("report.txt")
        self.assertIn("LangGraph", result.content)
        self.assertFalse(result.truncated)

    def test_file_path_restriction(self):
        for path in ("../.env", "/etc/passwd", r"C:\secret.txt", "missing.txt"):
            with self.subTest(path=path), self.assertRaises((ValueError, FileNotFoundError)):
                read_file(path)

    def test_large_file_and_truncation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "long.txt").write_text("a" * 13_000, encoding="utf-8")
            self.assertTrue(read_file("long.txt", root=root).truncated)
            (root / "big.txt").write_text("a" * 65_000, encoding="utf-8")
            with self.assertRaises(ValueError):
                read_file("big.txt", root=root)

    def test_symlink_escape(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data"
            root.mkdir()
            outside = root.parent / "secret.txt"
            outside.write_text("secret", encoding="utf-8")
            try:
                (root / "link.txt").symlink_to(outside)
            except (OSError, NotImplementedError):
                self.skipTest("Symlinks unavailable on this system")
            with self.assertRaises(ValueError):
                read_file("link.txt", root=root)

    def test_local_search(self):
        result = search_text("langgraph")
        self.assertEqual(result.matches[0].filename, "report.txt")
        self.assertEqual(result.matches[0].line, 2)
        self.assertEqual(search_text("not-present-123").matches, [])

    def test_search_max_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.txt").write_text("word\nword\nword", encoding="utf-8")
            self.assertEqual(len(search_text("word", 2, root=root).matches), 2)

    def test_offline_arguments(self):
        self.assertEqual(offline_planner("Посчитай 2+2").tool_args, {"expression": "2+2"})
        self.assertEqual(offline_planner("Прочитай файл report.txt").tool_args, {"filename": "report.txt"})
        self.assertEqual(offline_planner("Найди информацию о LangGraph").tool_args, {"query": "LangGraph"})

    def test_observation_updates_state_and_finalization(self):
        state = AgentState(goal="test", pending_observation=Observation(tool="calculator", ok=True,
                           result=CalculatorOutput(expression="2+2", result=4)))
        update = observe(state)
        after = AgentState.model_validate({**state.model_dump(), **update})
        self.assertEqual(state.observations, [])
        self.assertIsNone(after.pending_observation)
        self.assertEqual(after.history[-1]["role"], "tool")
        final = finalize(after)
        self.assertEqual(final["final_answer"], "2+2 = 4")
        self.assertEqual(final["status"], "completed")
        self.assertEqual(final["stop_reason"], "plan_completed")


@unittest.skipUnless(importlib.util.find_spec("langchain_core"), "Install LangChain for actual tool integration")
class LangChainToolTests(unittest.TestCase):
    def test_registered_tools_and_validated_outputs(self):
        from tools import TOOL_REGISTRY
        from tool_schemas import FileOutput, SearchOutput
        self.assertEqual(set(TOOL_REGISTRY), {"calculator", "read_local_file", "text_search"})
        cases = [("calculator", {"expression": "2+2"}, CalculatorOutput),
                 ("read_local_file", {"filename": "report.txt"}, FileOutput),
                 ("text_search", {"query": "LangGraph"}, SearchOutput)]
        for name, args, output in cases:
            with self.subTest(tool=name):
                tool = TOOL_REGISTRY[name]
                self.assertIsNotNone(tool.args_schema)
                output.model_validate_json(tool.invoke(args))

    def test_missing_tool_arguments(self):
        from tools import calculator
        with self.assertRaises(ValidationError):
            calculator.invoke({})


if __name__ == "__main__":
    unittest.main()
