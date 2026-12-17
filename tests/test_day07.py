"""Final acceptance contracts and end-to-end CLI smoke tests."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from acceptance import check_case
from test_day06 import instrumented_fixture

ROOT = Path(__file__).resolve().parents[1]
CASES = json.loads((ROOT / 'examples/final_demo.json').read_text(encoding='utf-8'))


class AcceptanceTests(unittest.TestCase):
    def test_all_cases_node_harness(self):
        for case in CASES:
            with self.subTest(case=case['name']):
                state = instrumented_fixture(case['goal'], case['max_steps'])
                self.assertEqual(check_case(state, case), [])

    def test_detect_wrong_result(self):
        state = instrumented_fixture(CASES[0]['goal'])
        self.assertTrue(check_case(state.model_copy(update={'final_answer': 'wrong'}), CASES[0]))

    def test_detect_missing_trace(self):
        state = instrumented_fixture(CASES[0]['goal'])
        self.assertTrue(check_case(state.model_copy(update={'trace': []}), CASES[0]))

    def test_detect_wrong_call_count(self):
        state = instrumented_fixture(CASES[0]['goal'])
        errors = check_case(state.model_copy(update={'tool_invocations': 2}), CASES[0])
        self.assertIn('tool calls differ from node trace', errors)

    def test_detect_missing_evidence(self):
        state = instrumented_fixture(CASES[0]['goal'])
        self.assertTrue(check_case(state.model_copy(update={'observations': []}), CASES[0]))

    def test_fixture_names_and_success_coverage(self):
        self.assertEqual(len({c['name'] for c in CASES}), len(CASES))
        self.assertGreaterEqual(sum(c['expected']['status'] == 'completed' for c in CASES), 5)


HAS_DEPS = all(importlib.util.find_spec(n) for n in ('langgraph','langchain_core'))


@unittest.skipUnless(HAS_DEPS, 'Install requirements.txt for actual LangGraph integration')
class FinalGraphTests(unittest.TestCase):
    def test_real_graph_all_cases(self):
        from graph import build_graph, run_agent
        from planner import offline_workflow
        with patch.dict(os.environ, {'LANGSMITH_TRACING':'false','LANGCHAIN_TRACING_V2':'false'}):
            graph = build_graph(offline_workflow)
            for case in CASES:
                with self.subTest(case=case['name']):
                    state = run_agent(graph, case['goal'], case['max_steps'], mode='offline')
                    self.assertEqual(check_case(state, case), [])

    def test_cli_acceptance_and_exports(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = subprocess.run([sys.executable,'main.py','--final-demo','--trace-dir',tmp,'--json'], cwd=ROOT,
                                 capture_output=True, encoding='utf-8', timeout=90,
                                 env={**os.environ,'PYTHONIOENCODING':'utf-8','LANGSMITH_TRACING':'true'})
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(len(json.loads(run.stdout)), len(CASES))
            reports = [json.loads(p.read_text(encoding='utf-8')) for p in Path(tmp).glob('*.json')]
            self.assertEqual(len(reports), len(CASES))
            self.assertTrue(all(r['acceptance']['passed'] and not r['remote_tracing_enabled'] for r in reports))
            self.assertIn('Final demo: 8/8 passed', run.stderr)


if __name__ == '__main__':
    unittest.main()
