"""Product-level acceptance checks for the deterministic offline demo."""
from schemas import AgentState


def check_case(state: AgentState, case: dict) -> list[str]:
    """Report every mismatch; no asserts that disappear under python -O."""
    errors = []
    expected = case['expected']
    actual = {
        'status': state.status, 'stop_reason': state.stop_reason,
        'steps': state.current_step, 'tool_invocations': state.tool_invocations,
        'reused': sum(c.reused for c in state.done_criteria),
        'criteria_met': sum(c.status == 'met' for c in state.done_criteria),
        'criteria_total': len(state.done_criteria),
    }
    for key, value in expected.items():
        if actual.get(key) != value:
            errors.append(f'{key}: expected={value!r}, actual={actual.get(key)!r}')
    for fragment in case['answer_contains']:
        if fragment not in (state.final_answer or ''):
            errors.append(f'answer missing: {fragment!r}')
    if not state.trace or state.trace[-1].event != 'stop' or not state.trace[-1].detail.startswith(f'{state.stop_reason}:'):
        errors.append('trace must end with matching stop reason')
    if not state.state_trace or state.state_trace[-1].node != 'finalize':
        errors.append('missing finalization snapshot')
    elif state.state_trace[-1].status != state.status or state.state_trace[-1].stop_reason != state.stop_reason:
        errors.append('final snapshot differs from state')
    if state.current_step > state.max_steps:
        errors.append('step budget exceeded')
    if state.pending_observation is not None or state.pending_reuse_index is not None:
        errors.append('unprocessed observation')
    dispatches = [n for n in state.state_trace if n.node == 'acting']
    if sum(n.tool_dispatch == 'called' for n in dispatches) != state.tool_invocations:
        errors.append('tool calls differ from node trace')
    if [n.pending_tool for n in dispatches] != case['tools']:
        errors.append('unexpected tool order')
    for criterion in state.done_criteria:
        index = criterion.observation_index
        if criterion.status in ('met', 'failed'):
            if index is None or not 0 <= index < len(state.observations):
                errors.append(f'missing observation for step {criterion.step}')
            elif state.observations[index].ok != (criterion.status == 'met'):
                errors.append(f'observation/criterion mismatch at step {criterion.step}')
    return errors
