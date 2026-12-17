"""Environment configuration. Secrets are never committed."""
import os
from pathlib import Path

from dotenv import load_dotenv


def load_settings() -> None:
    load_dotenv(Path(__file__).with_name(".env"), override=False)


def groq_model_name() -> str:
    return os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")


def configure_tracing(*, offline: bool = False) -> bool:
    """Configure native LangChain tracing before importing graph/model modules."""
    value = os.getenv("LANGSMITH_TRACING", os.getenv("LANGCHAIN_TRACING_V2", "false"))
    enabled = not offline and value.strip().lower() in {"true", "1", "yes"}
    # Canonical value wins; disable legacy alias too, so offline is local only.
    os.environ["LANGSMITH_TRACING"] = "true" if enabled else "false"
    os.environ["LANGCHAIN_TRACING_V2"] = "true" if enabled else "false"
    if enabled:
        if not (os.getenv("LANGSMITH_API_KEY") or "").strip():
            raise ValueError("LANGSMITH_TRACING=true requires LANGSMITH_API_KEY; or disable tracing")
        os.environ.setdefault("LANGSMITH_PROJECT", "ai-task-agent")
    return enabled
