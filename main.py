"""CLI: real LLM by default, explicit offline mode for smoke tests."""
import argparse
import json
import logging
import os
from pathlib import Path

from settings import load_settings


def main() -> int:
    parser = argparse.ArgumentParser(description="Task Execution Agent — Day 5")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--goal", help="User goal")
    source.add_argument("--demo", action="store_true", help="Run example goals")
    source.add_argument("--guardrails-demo", action="store_true", help="Run offline stopping/error scenarios")
    source.add_argument("--graph", action="store_true", help="Print Mermaid graph")
    parser.add_argument("--offline", action="store_true", help="Use deterministic planner instead of LLM")
    parser.add_argument("--max-steps", type=int, default=5)
    parser.add_argument("--json", action="store_true", help="Print complete state as JSON")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    load_settings()
    if args.guardrails_demo:
        args.offline = True
    if args.offline or args.graph:
        # Disable remote tracing in offline runs, even if enabled in .env.
        os.environ["LANGSMITH_TRACING"] = "false"
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
    try:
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
        cases = [(goal, args.max_steps, None) for goal in goals]
        if args.guardrails_demo:
            fixtures = json.loads(Path(__file__).with_name("examples").joinpath("guardrails.json").read_text(encoding="utf-8"))
            cases = [(case["goal"], case["max_steps"], case["expected_stop_reason"]) for case in fixtures]
        results = []
        mismatches = 0
        for goal, max_steps, expected in cases:
            state = run_agent(graph, goal, max_steps)
            results.append(state.model_dump(mode="json"))
            if expected is not None:
                ok = state.stop_reason == expected
                mismatches += int(not ok)
                logging.info("guardrails_demo: %s expected=%s actual=%s", "PASS" if ok else "FAIL", expected, state.stop_reason)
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
                          f"no_progress={snap.no_progress_streak}, stop={snap.stop_reason}")
                print(f"Memory: real tool calls={state.tool_invocations}, "
                      f"reused={sum(c.reused for c in state.done_criteria)}")
        if args.json:
            print(json.dumps(results if args.demo or args.guardrails_demo else results[0], ensure_ascii=False, indent=2))
        if args.guardrails_demo:
            logging.info("Guardrails demo: %s/%s passed", len(cases)-mismatches, len(cases))
        return 1 if mismatches else 0
    except Exception as exc:
        # No silent offline fallback: failed live runs must be visible.
        logging.error("%s: %s", type(exc).__name__, exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
