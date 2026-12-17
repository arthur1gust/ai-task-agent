"""Local trace export and deterministic diagnostics (no remote dependencies)."""
import json
from pathlib import Path
from uuid import UUID
from schemas import AgentState


def make_report(state: AgentState, *, run_id: UUID, mode: str, scenario: str,
                elapsed_ms: float, remote_enabled: bool = False) -> dict:
    criteria = state.done_criteria
    met = sum(c.status == 'met' for c in criteria)
    outcome = ('success' if state.status == 'completed' else 'partial' if met else 'error')
    return {
        'schema_version': 1, 'run_id': str(run_id), 'mode': mode, 'scenario': scenario,
        'remote_tracing_enabled': remote_enabled,  # configuration, not delivery confirmation
        'goal': state.goal, 'plan': state.plan, 'outcome': outcome,
        'status': state.status, 'stop_reason': state.stop_reason,
        'stop_detail': state.stop_detail, 'elapsed_ms': round(elapsed_ms, 3),
        'metrics': {'steps': state.current_step, 'max_steps': state.max_steps,
                    'tool_invocations': state.tool_invocations,
                    'reused': sum(c.reused for c in criteria), 'criteria_met': met,
                    'criteria_total': len(criteria)},
        'trace': [e.model_dump(mode='json') for e in state.trace],
        'nodes': [s.model_dump(mode='json') for s in state.state_trace],
        'criteria': [{'step': c.step, 'status': c.status, 'reused': c.reused,
                      'observation_index': c.observation_index} for c in criteria],
    }


def save_report(report: dict, directory: Path) -> Path:
    """One unique JSON per execution; never overwrite another trace."""
    directory.mkdir(parents=True, exist_ok=True)
    run_id = UUID(report['run_id'])
    path = directory / f'{run_id}.json'
    with path.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    return path
