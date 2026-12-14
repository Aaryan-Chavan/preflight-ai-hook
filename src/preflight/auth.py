import json
import platform
import socket
import uuid
from pathlib import Path

import typer
from pydantic import BaseModel
from rich.console import Console

console = Console()

# We store the config in the user's home directory under .preflight/
CONFIG_DIR = Path.home() / ".preflight"
CONFIG_FILE = CONFIG_DIR / "config.json"


class PreflightConfig(BaseModel):
    api_key: str = ""
    llm_provider: str = "Local LLM (Ollama)"
    llm_model: str = ""
    local_model: str = ""  # Kept for backward compatibility with older config.json files
    user_id: str
    device_id: str
    device_name: str
    os_type: str


def get_hardware_uuid() -> str:
    """Generates a stable, unique ID based on the machine's hardware MAC address."""
    node = uuid.getnode()
    return f"dev-{uuid.UUID(int=node).hex[-12:]}"


def login_user(api_key: str) -> str:
    """Validates the key (or local bypass token) and returns a deterministic user_id."""
    if not api_key:
        raise ValueError("API Key cannot be empty.")
    return f"usr_{api_key[:8]}"


def register_device(
    user_id: str,
    api_key: str = "",
    llm_provider: str = "Local LLM (Ollama)",
    llm_model: str = "",
) -> str:
    """Registers this physical machine and persists LLM + device config cleanly."""
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)

    device_id = get_hardware_uuid()
    device_name = socket.gethostname()
    os_type = platform.system()

    config = PreflightConfig(
        api_key=api_key,
        llm_provider=llm_provider,
        llm_model=llm_model,
        local_model=llm_model if llm_provider == "Local LLM (Ollama)" else "",
        user_id=user_id,
        device_id=device_id,
        device_name=device_name,
        os_type=os_type,
    )

    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        f.write(config.model_dump_json(indent=4))

    return device_id


def load_config() -> PreflightConfig:
    """Loads the config file. Fails if the user hasn't run setup yet."""
    if not CONFIG_FILE.exists():
        console.print("[red]Not authenticated. Please run 'preflight init' first.[/red]")
        raise typer.Exit(code=1)

    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
        return PreflightConfig(**data)