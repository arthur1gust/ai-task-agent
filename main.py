"""CLI: real LLM by default, explicit offline mode for smoke tests."""
import argparse
import json
import logging
import os
from pathlib import Path

from settings import load_settings


def main() -> int:
    parser = argparse.ArgumentParser(description="Task Execution Agent — Day 3")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--goal", help="User goal")
    source.add_argument("--demo", action="store_true", help="Run example goals")
    source.add_argument("--graph", action="store_true", help="Print Mermaid graph")
    parser.add_argument("--offline", action="store_true", help="Use deterministic planner instead of LLM")
    parser.add_argument("--max-steps", type=int, default=5)
    parser.add_argument("--json", action="store_true", help="Print complete state as JSON")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    load_settings()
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
        results = []
        for goal in goals:
            state = run_agent(graph, goal, args.max_steps)
            results.append(state.model_dump(mode="json"))
            if not args.json:
                print(f"\nGoal: {state.goal}\nStep: {state.current_step}/{state.max_steps}\nStatus: {state.status}\n{state.final_answer}")
                print("Trace:")
                for event in state.trace:
                    detail = event.detail.replace("\n", " ")
                    print(f"  [{event.step}] {event.event}: {detail[:500]}" + (" …" if len(detail) > 500 else ""))
        if args.json:
            print(json.dumps(results if args.demo else results[0], ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        # No silent offline fallback: failed live runs must be visible.
        logging.error("%s: %s", type(exc).__name__, exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
