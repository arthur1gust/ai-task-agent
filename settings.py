"""Environment configuration. Secrets are never committed."""
import os
from pathlib import Path

from dotenv import load_dotenv


def load_settings() -> None:
    load_dotenv(Path(__file__).with_name(".env"), override=False)


def groq_model_name() -> str:
    return os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
