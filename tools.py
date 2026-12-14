"""LangChain tool abstraction, explicit Pydantic argument schemas."""
from langchain_core.tools import tool

from tool_impl import calculate, read_file, search_text
from tool_schemas import CalculatorInput, FileInput, SearchInput


@tool(args_schema=CalculatorInput)
def calculator(expression: str) -> str:
    """Calculate a numeric expression using +, -, *, /, //, %, parentheses. No code or variables."""
    return calculate(expression).model_dump_json()


@tool(args_schema=FileInput)
def read_local_file(filename: str) -> str:
    """Read UTF-8 .txt, .md, .csv in data/. Use relative names such as report.txt. Does not summarize."""
    return read_file(filename).model_dump_json()


@tool(args_schema=SearchInput)
def text_search(query: str, max_results: int = 5) -> str:
    """Search a keyword or exact phrase in local data/ files. Not an internet search."""
    return search_text(query, max_results).model_dump_json()


TOOLS = [calculator, read_local_file, text_search]
TOOL_REGISTRY = {tool.name: tool for tool in TOOLS}
ACTION_TO_TOOL = {"calculate": "calculator", "read_file": "read_local_file", "search": "text_search"}
