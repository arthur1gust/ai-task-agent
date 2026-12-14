"""Validated input and output contracts for the three tools."""
from pydantic import BaseModel, ConfigDict, Field


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class CalculatorInput(Contract):
    expression: str = Field(min_length=1, max_length=200, description="Arithmetic expression, e.g. (1250 + 875) / 2")


class CalculatorOutput(Contract):
    expression: str
    result: int | float


class FileInput(Contract):
    filename: str = Field(min_length=1, max_length=200, description="Relative .txt, .md or .csv path within data/")


class FileOutput(Contract):
    filename: str
    content: str
    truncated: bool


class SearchInput(Contract):
    query: str = Field(min_length=1, max_length=200, description="Keyword or exact phrase to search for locally")
    max_results: int = Field(default=5, ge=1, le=20)


class SearchHit(Contract):
    filename: str
    line: int = Field(ge=1)
    text: str


class SearchOutput(Contract):
    query: str
    matches: list[SearchHit]
    skipped_files: int = Field(default=0, ge=0)


class Observation(Contract):
    tool: str
    ok: bool
    result: CalculatorOutput | FileOutput | SearchOutput | None = None
    error: str | None = None
