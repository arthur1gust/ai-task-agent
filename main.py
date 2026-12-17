"""CLI: real LLM by default, explicit offline mode for smoke tests."""
import argparse
import json
import logging
from time import perf_counter
from uuid import uuid4
from pathlib import Path

from settings import load_settings, configure_tracing
from observability import make_report, save_report


def main() -> int:
    parser = argparse.ArgumentParser(description="AI Task Execution Agent — final mini-product")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--goal", help="User goal")
    source.add_argument("--demo", action="store_true", help="Run example goals")
    source.add_argument("--guardrails-demo", action="store_true", help="Run offline stopping/error scenarios")
    source.add_argument("--observability-demo", action="store_true", help="Run 3 offline diagnostics and export JSON traces")
    source.add_argument("--final-demo", action="store_true", help="Run 8 offline acceptance scenarios and export traces")
    source.add_argument("--graph", action="store_true", help="Print Mermaid graph")
    parser.add_argument("--offline", action="store_true", help="Use deterministic planner instead of LLM")
    parser.add_argument("--max-steps", type=int, default=5)
    parser.add_argument("--trace-dir", type=Path, help="Export one diagnostic JSON file per run")
    parser.add_argument("--json", action="store_true", help="Print complete state as JSON")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    load_settings()
    if args.guardrails_demo or args.observability_demo or args.final_demo:
        args.offline = True
    if (args.observability_demo or args.final_demo) and args.trace_dir is None:
        args.trace_dir = Path(__file__).with_name("traces")
    remote_enabled = False
    try:
        remote_enabled = configure_tracing(offline=args.offline or args.graph)
        logging.info("langsmith: %s", "enabled (delivery not yet verified)" if remote_enabled else "disabled")
        from graph import build_graph, run_agent
        from planner import create_live_planner, offline_workflow

        if not 1 <= args.max_steps <= 100:
            raise ValueError("--max-steps must be between 1 and 100")
        if args.graph:
            print(build_graph(offline_workflow).get_graph().draw_mermaid())
            return 0
        planner = offline_workflow if args.offline else create_live_planner()
        graph = build_graph(planner)
        mode = "OFFLINE (rule-based planner; no LLM)" if args.offline else "LIVE (Groq LLM)"
        logging.info("mode: %s", mode)
        goals = json.loads(Path(__file__).with_name("examples").joinpath("goals.json").read_text(encoding="utf-8")) if args.demo else [args.goal]
        cases = [(goal, args.max_steps, None, "demo" if args.demo else "custom", None) for goal in goals]
        if args.guardrails_demo:
            fixtures = json.loads(Path(__file__).with_name("examples").joinpath("guardrails.json").read_text(encoding="utf-8"))
            cases = [(case["goal"], case["max_steps"], case["expected_stop_reason"], "guardrails", None) for case in fixtures]
        if args.observability_demo:
            fixtures = json.loads(Path(__file__).with_name("examples").joinpath("observability.json").read_text(encoding="utf-8"))
            cases = [(c["goal"], c["max_steps"], c["expected_stop_reason"], c["name"], c["expected_outcome"]) for c in fixtures]
        acceptance_cases = {}
        if args.final_demo:
            from acceptance import check_case
            fixtures = json.loads(Path(__file__).with_name("examples").joinpath("final_demo.json").read_text(encoding="utf-8"))
            acceptance_cases = {c["name"]: c for c in fixtures}
            cases = [(c["goal"], c["max_steps"], None, c["name"], None) for c in fixtures]
        results = []
        mismatches = 0
        for goal, max_steps, expected, scenario, expected_outcome in cases:
            run_id = uuid4()
            run_mode = "offline" if args.offline else "live"
            logging.info("run_start: run_id=%s scenario=%s", run_id, scenario)
            started = perf_counter()
            state = run_agent(graph, goal, max_steps, run_id=run_id, mode=run_mode, scenario=scenario)
            report = make_report(state, run_id=run_id, mode=run_mode, scenario=scenario,
                                 elapsed_ms=(perf_counter()-started)*1000, remote_enabled=remote_enabled)
            logging.info("run_end: run_id=%s outcome=%s stop=%s elapsed_ms=%.3f", run_id, report["outcome"], state.stop_reason, report["elapsed_ms"])
            if args.final_demo:
                errors = check_case(state, acceptance_cases[scenario])
                mismatches += int(bool(errors))
                report["acceptance"] = {"passed": not errors, "errors": errors}
                logging.info("final_demo: %s scenario=%s errors=%s", "FAIL" if errors else "PASS", scenario, errors)
            if args.trace_dir is not None:
                path = save_report(report, args.trace_dir)
                logging.info("trace_saved: %s", path)
            results.append(state.model_dump(mode="json"))
            if expected is not None:
                ok = state.stop_reason == expected and (expected_outcome is None or report["outcome"] == expected_outcome)
                mismatches += int(not ok)
                logging.info("%s: %s expected=%s actual=%s outcome=%s", "observability_demo" if args.observability_demo else "guardrails_demo", "PASS" if ok else "FAIL", expected, state.stop_reason, report["outcome"])
            if not args.json:
                print(f"\nGoal: {state.goal}\nStep: {state.current_step}/{state.max_steps}\nStatus: {state.status}\nStop reason: {state.stop_reason}\n{state.final_answer}")
                print("Trace:")
                for event in state.trace:
                    detail = event.detail.replace("\n", " ")
                    print(f"  [{event.step}] {event.event}: {detail[:500]}" + (" …" if len(detail) > 500 else ""))
                print("State trace (after each node):")
                for snap in state.state_trace:
                    print(f"  [{snap.step}] {snap.node}: status={snap.status}; "
                          f"observations={snap.observations}, tool_results={snap.tool_results}, "
                          f"notes={snap.notes}, criteria={snap.criteria_met}/{snap.criteria_total}, "
                          f"pending={snap.pending_tool}, reuse={snap.pending_reuse}, "
                          f"no_progress={snap.no_progress_streak}, stop={snap.stop_reason}, "
                          f"calls={snap.tool_invocations}, dispatch={snap.tool_dispatch}, elapsed_ms={snap.elapsed_ms:.3f}")
                print(f"Memory: real tool calls={state.tool_invocations}, "
                      f"reused={sum(c.reused for c in state.done_criteria)}")
        if args.json:
            print(json.dumps(results if args.demo or args.guardrails_demo or args.observability_demo or args.final_demo else results[0], ensure_ascii=False, indent=2))
        if args.guardrails_demo:
            logging.info("Guardrails demo: %s/%s passed", len(cases)-mismatches, len(cases))
        if args.observability_demo:
            logging.info("Observability demo: %s/%s passed", len(cases)-mismatches, len(cases))
        if args.final_demo:
            logging.info("Final demo: %s/%s passed", len(cases)-mismatches, len(cases))
        return 1 if mismatches else 0
    except Exception as exc:
        # No silent offline fallback: failed live runs must be visible.
        logging.error("%s: %s", type(exc).__name__, exc)
        return 1
    finally:
        if remote_enabled:
            try:
                from langchain_core.tracers.langchain import wait_for_all_tracers
                wait_for_all_tracers()
            except Exception as exc:
                logging.warning("langsmith_flush_error: %s", type(exc).__name__)


if __name__ == "__main__":
    raise SystemExit(main())
