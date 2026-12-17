"""Centralized state and validated planner response."""
from typing import Literal, Any

from tool_schemas import Observation

from pydantic import BaseModel, ConfigDict, Field, model_validator


class NextAction(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    action: Literal["calculate", "search", "read_file", "clarify"]
    instruction: str = Field(min_length=1, max_length=1500)
    tool_args: dict[str, Any] = Field(default_factory=dict)
    tool_call_id: str | None = None


class Plan(BaseModel):
    """Ordered tool-oriented steps, one tool call per step."""
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    steps: list[str] = Field(min_length=1, max_length=100)

    @model_validator(mode="after")
    def check_steps(self):
        if any(not step.strip() or len(step) > 1500 for step in self.steps):
            raise ValueError("Every plan step must contain 1–1500 characters")
        self.steps = [step.strip() for step in self.steps]
        return self


StopReason = Literal["plan_completed", "step_limit", "tool_error", "bad_arguments",
                     "no_progress", "clarification_required", "planner_error", "incomplete_plan"]


class TraceEvent(BaseModel):
    event: Literal["plan", "action", "observation", "reuse", "stop"]
    step: int = Field(ge=0)
    detail: str


class ToolResultRef(BaseModel):
    """Index into the evidence store; no duplicate raw payload."""
    tool: str
    observation_index: int = Field(ge=0)
    summary: str = Field(max_length=300)
    last_used_step: int = Field(ge=0)


class DoneCriterion(BaseModel):
    step: int = Field(ge=1)
    requirement: str
    tool_invocations: int = Field(default=0, ge=0)
    no_progress_streak: int = Field(default=0, ge=0)
    stop_reason: StopReason | None = None
    stop_detail: str | None = None
    status: Literal["loop_detected", "planner_error", "pending", "met", "failed"] = "pending"
    observation_index: int | None = Field(default=None, ge=0)
    reused: bool = False


class StateSnapshot(BaseModel):
    elapsed_ms: float = Field(default=0, ge=0)
    tool_invocations: int = Field(default=0, ge=0)
    tool_dispatch: Literal["called", "reused", "rejected", "not_invoked"] | None = None
    node: str
    step: int
    status: str
    observations: int
    tool_results: int
    notes: int
    last_note: str | None = None
    criteria_met: int
    criteria_total: int
    pending_tool: str | None = None
    pending_reuse: bool = False
    next_action: str | None = None
    no_progress_streak: int = 0
    stop_reason: StopReason | None = None


class AgentState(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    goal: str = Field(min_length=1, max_length=10000)
    history: list[dict[str, str]] = Field(default_factory=list)
    current_step: int = Field(default=0, ge=0)
    max_steps: int = Field(default=5, ge=1, le=100)
    plan: list[str] = Field(default_factory=list)
    trace: list[TraceEvent] = Field(default_factory=list)
    next_action: NextAction | None = None
    final_answer: str | None = None
    observations: list[Observation] = Field(default_factory=list)
    pending_observation: Observation | None = None
    pending_reuse_index: int | None = Field(default=None, ge=0)
    tool_results: dict[str, ToolResultRef] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list, max_length=8)
    done_criteria: list[DoneCriterion] = Field(default_factory=list)
    state_trace: list[StateSnapshot] = Field(default_factory=list)
    tool_invocations: int = Field(default=0, ge=0)
    no_progress_streak: int = Field(default=0, ge=0)
    stop_reason: StopReason | None = None
    stop_detail: str | None = None
    status: Literal["loop_detected", "planner_error", "pending", "planned", "limit_reached", "observed", "completed", "tool_error", "needs_clarification"] = "pending"

    @model_validator(mode="after")
    def check_step_limit(self):
        if self.current_step > self.max_steps:
            raise ValueError("current_step cannot exceed max_steps")
        return self
