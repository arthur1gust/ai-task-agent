"""Local telemetry, config and actual LangGraph integration (no external API)."""
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import test_day05 as fixtures
from memory import with_snapshot
from observability import make_report, save_report
from schemas import AgentState
from settings import configure_tracing


def instrumented_fixture(goal, max_steps=5):
    # Reuse Day 5's isolated node/route harness with real node wrappers.
    # Tools use mock adapters around actual Python implementations; no graph runtime.
    original_factory = fixtures.make_planning_node
    with patch.multiple(fixtures,
                        make_planning_node=lambda p: with_snapshot('planning', original_factory(p)),
                        acting=with_snapshot('acting', fixtures.acting),
                        observe=with_snapshot('observation', fixtures.observe),
                        finalize=with_snapshot('finalize', fixtures.finalize)):
        return fixtures.node_fixture(goal, max_steps)[0]


def report_for(state):
    return make_report(state, run_id=uuid4(), mode='offline', scenario='test', elapsed_ms=1.0)


class TracingConfigTests(unittest.TestCase):
    def test_disabled_by_default(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(configure_tracing())
            self.assertEqual(os.environ['LANGSMITH_TRACING'], 'false')

    def test_enabled_and_custom_project(self):
        with patch.dict(os.environ, {'LANGSMITH_TRACING':'true', 'LANGSMITH_API_KEY':'fake-test-key', 'LANGSMITH_PROJECT':'custom'}, clear=True):
            self.assertTrue(configure_tracing())
            self.assertEqual(os.environ['LANGSMITH_PROJECT'], 'custom')

    def test_missing_key_rejected(self):
        with patch.dict(os.environ, {'LANGSMITH_TRACING':'true'}, clear=True):
            with self.assertRaisesRegex(ValueError, 'LANGSMITH_API_KEY'):
                configure_tracing()

    def test_offline_overrides_both_flags(self):
        with patch.dict(os.environ, {'LANGSMITH_TRACING':'true','LANGCHAIN_TRACING_V2':'true'}, clear=True):
            self.assertFalse(configure_tracing(offline=True))
            self.assertEqual(os.environ['LANGCHAIN_TRACING_V2'], 'false')
            self.assertEqual(os.environ['LANGSMITH_TRACING'], 'false')

    def test_canonical_flag_wins(self):
        with patch.dict(os.environ, {'LANGSMITH_TRACING':'false','LANGCHAIN_TRACING_V2':'true'}, clear=True):
            self.assertFalse(configure_tracing())


class ObservabilityTests(unittest.TestCase):
    def test_three_scenarios(self):
        cases = json.loads(Path(__file__).resolve().parents[1].joinpath('examples/observability.json').read_text(encoding='utf-8'))
        for case in cases:
            with self.subTest(case=case['name']):
                state = instrumented_fixture(case['goal'], case['max_steps'])
                report = report_for(state)
                self.assertEqual(report['outcome'], case['expected_outcome'])
                self.assertEqual(report['stop_reason'], case['expected_stop_reason'])
                self.assertEqual(report['nodes'][-1]['node'], 'finalize')
                self.assertEqual(report['trace'][-1]['event'], 'stop')
                self.assertEqual(report['metrics']['tool_invocations'], sum(n['tool_dispatch']=='called' for n in report['nodes']))
                self.assertTrue(all(n['elapsed_ms'] >= 0 for n in report['nodes']))

    def test_reconstruct_search_read(self):
        r = report_for(instrumented_fixture('Найди LangGraph, затем прочитай найденный файл.'))
        self.assertEqual([n['node'] for n in r['nodes']], ['planning','acting','observation']*2+['finalize'])
        self.assertEqual([e['event'] for e in r['trace']], ['plan','action','observation','action','observation','stop'])
        self.assertEqual([n['pending_tool'] for n in r['nodes'] if n['node']=='acting'], ['text_search','read_local_file'])
        self.assertIn('report.txt', r['trace'][2]['detail'])
        self.assertIn('report.txt', r['trace'][3]['detail'])
        self.assertEqual([n['criteria_met'] for n in r['nodes'] if n['node']=='observation'], [1,2])

    def test_reuse_and_loop_distinguishable(self):
        r = report_for(instrumented_fixture('Посчитай 2+2; затем посчитай 2+2; затем посчитай 2+2; затем посчитай 3*4'))
        self.assertEqual([n['tool_dispatch'] for n in r['nodes'] if n['node']=='acting'], ['called','reused','reused'])
        self.assertEqual(r['stop_reason'], 'no_progress')
        self.assertEqual(r['nodes'][-1]['no_progress_streak'], 2)
        self.assertEqual(r['metrics']['tool_invocations'], 1)

    def test_rejection_distinct_from_call(self):
        r = report_for(instrumented_fixture('Посчитай'))
        self.assertEqual(r['metrics']['tool_invocations'], 0)
        self.assertEqual(r['nodes'][1]['tool_dispatch'], 'rejected')
        self.assertEqual(r['stop_reason'], 'bad_arguments')

    def test_export_unique_and_roundtrip(self):
        state = instrumented_fixture('Посчитай 2+2')
        a,b = report_for(state),report_for(state)
        with tempfile.TemporaryDirectory() as tmp:
            path = save_report(a, Path(tmp))
            self.assertEqual(json.loads(path.read_text(encoding='utf-8')), a)
            self.assertNotEqual(path, save_report(b, Path(tmp)))
            with self.assertRaises(FileExistsError):
                save_report(a, Path(tmp))

    def test_logs_node_start_and_updated_state(self):
        with self.assertLogs('memory', level='INFO') as logs:
            with_snapshot('test', lambda _: {'status':'planned'})(AgentState(goal='test'))
        self.assertIn('node_start: node=test', logs.output[0])
        self.assertIn('updated_state: node=test', logs.output[1])

    def test_node_exception_logged_and_not_swallowed(self):
        def fail(_):
            raise RuntimeError('unexpected')
        with self.assertLogs('memory', level='INFO') as logs:
            with self.assertRaises(RuntimeError):
                with_snapshot('test', fail)(AgentState(goal='test'))
        self.assertIn('node_error: node=test', logs.output[-1])

    def test_report_does_not_include_environment_secret(self):
        with patch.dict(os.environ, {'LANGSMITH_API_KEY':'unique-secret-value'}):
            report = report_for(instrumented_fixture('Посчитай 2+2'))
        self.assertNotIn('unique-secret-value', json.dumps(report))
        self.assertFalse(report['remote_tracing_enabled'])


HAS_DEPS = all(importlib.util.find_spec(n) for n in ('langgraph','langchain_core'))

@unittest.skipUnless(HAS_DEPS, 'Install requirements.txt to test actual LangGraph')
class RealGraphObservabilityTests(unittest.TestCase):
    def test_real_graph_and_export_three_cases(self):
        from graph import build_graph, run_agent
        from planner import offline_workflow
        cases = json.loads(Path(__file__).resolve().parents[1].joinpath('examples/observability.json').read_text(encoding='utf-8'))
        with patch.dict(os.environ, {'LANGSMITH_TRACING':'false','LANGCHAIN_TRACING_V2':'false'}), tempfile.TemporaryDirectory() as tmp:
            graph = build_graph(offline_workflow)
            for case in cases:
                run_id = uuid4()
                state = run_agent(graph, case['goal'], case['max_steps'], run_id=run_id, mode='offline', scenario=case['name'])
                report = make_report(state, run_id=run_id, mode='offline', scenario=case['name'], elapsed_ms=0)
                self.assertEqual(report['outcome'], case['expected_outcome'])
                self.assertEqual(report['stop_reason'], case['expected_stop_reason'])
                self.assertEqual(report['nodes'][-1]['node'], 'finalize')
                self.assertEqual(json.loads(save_report(report, Path(tmp)).read_text(encoding='utf-8'))['run_id'], str(run_id))

    def test_cli_demo_json_and_exit(self):
        import subprocess, sys
        with tempfile.TemporaryDirectory() as tmp:
            run = subprocess.run([sys.executable, 'main.py', '--observability-demo', '--trace-dir', tmp, '--json'],
                                 cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, encoding='utf-8',
                                 env={**os.environ,'PYTHONIOENCODING':'utf-8','LANGSMITH_TRACING':'true'})
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(len(json.loads(run.stdout)), 3)
            self.assertEqual(len(list(Path(tmp).glob('*.json'))), 3)
            self.assertIn('Observability demo: 3/3 passed', run.stderr)


if __name__ == '__main__':
    unittest.main()
