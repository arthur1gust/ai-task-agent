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


class TraceEvent(BaseModel):
    event: Literal["plan", "action", "observation"]
    step: int = Field(ge=0)
    detail: str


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
    status: Literal["pending", "planned", "limit_reached", "observed", "completed", "tool_error", "needs_clarification"] = "pending"

    @model_validator(mode="after")
    def check_step_limit(self):
        if self.current_step > self.max_steps:
            raise ValueError("current_step cannot exceed max_steps")
        return self
