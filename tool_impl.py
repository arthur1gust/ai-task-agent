"""Local tool logic; no network or arbitrary code execution."""
import ast
import math
import operator
from pathlib import Path

from tool_schemas import (CalculatorInput, CalculatorOutput, FileInput, FileOutput,
                          SearchInput, SearchOutput, SearchHit)

DATA_DIR = Path(__file__).resolve().parent / "data"
MAX_BYTES = 64_000
MAX_CHARS = 12_000
EXTENSIONS = {".txt", ".md", ".csv"}
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}


def _bounded(value):
    if type(value) not in (int, float) or abs(value) > 10**15 or not math.isfinite(value):
        raise ValueError("Число вне допустимого диапазона (+/- 10^15).")
    return value


def calculate(expression: str) -> CalculatorOutput:
    request = CalculatorInput(expression=expression)
    expression = request.expression.replace("×", "*").replace("÷", "/").replace("−", "-")
    tree = ast.parse(expression, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 80:
        raise ValueError("Слишком сложное выражение.")

    def visit(node):
        if isinstance(node, ast.Constant):
            return _bounded(node.value)
        if isinstance(node, ast.UnaryOp) and type(node.op) in (ast.UAdd, ast.USub):
            value = visit(node.operand)
            return _bounded(-value if isinstance(node.op, ast.USub) else value)
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return _bounded(OPS[type(node.op)](visit(node.left), visit(node.right)))
        raise ValueError("Разрешены только числа, скобки и операции + - * / // %.")

    return CalculatorOutput(expression=expression, result=visit(tree.body))


def _safe_path(filename: str, root: Path) -> Path:
    root = root.resolve()
    relative = Path(filename)
    if relative.is_absolute() or relative.drive or ".." in relative.parts or "\\" in filename or ":" in filename:
        raise ValueError("Разрешены только относительные пути внутри data/.")
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Выход за пределы data/ запрещён.")
    if path.suffix.lower() not in EXTENSIONS:
        raise ValueError("Поддерживаются только .txt, .md и .csv.")
    if not path.is_file():
        raise FileNotFoundError(f"Файл не найден: {filename}")
    return path


def _read(path: Path) -> str:
    with path.open("rb") as handle:
        raw = handle.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("Файл превышает лимит 64 000 байт.")
    return raw.decode("utf-8-sig")


def read_file(filename: str, *, root: Path = DATA_DIR) -> FileOutput:
    request = FileInput(filename=filename)
    path = _safe_path(request.filename, root)
    content = _read(path)
    return FileOutput(filename=path.relative_to(root.resolve()).as_posix(),
                      content=content[:MAX_CHARS], truncated=len(content) > MAX_CHARS)


def search_text(query: str, max_results: int = 5, *, root: Path = DATA_DIR) -> SearchOutput:
    request = SearchInput(query=query, max_results=max_results)
    matches, skipped = [], 0
    root = root.resolve()
    if not root.is_dir():
        raise FileNotFoundError("Папка data/ не найдена.")
    for candidate in sorted(root.rglob("*")):
        if candidate.suffix.lower() not in EXTENSIONS or not candidate.is_file():
            continue
        try:
            path = _safe_path(candidate.relative_to(root).as_posix(), root)
            content = _read(path)
        except (OSError, ValueError):
            skipped += 1
            continue
        for number, line in enumerate(content.splitlines(), 1):
            if request.query.casefold() in line.casefold():
                # Keep the matching segment visible even in long lines.
                position = line.casefold().find(request.query.casefold())
                start = max(0, position - 100)
                matches.append(SearchHit(filename=path.relative_to(root).as_posix(), line=number,
                                         text=line[start:start + 500]))
                if len(matches) >= request.max_results:
                    return SearchOutput(query=request.query, matches=matches, skipped_files=skipped)
    return SearchOutput(query=request.query, matches=matches, skipped_files=skipped)
