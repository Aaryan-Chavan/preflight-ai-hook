import hashlib
import json
import platform
import re
import socket
import subprocess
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
    user_name: str = ""
    user_email: str = ""
    user_id: str
    device_id: str
    device_name: str
    os_type: str


def _read_os_machine_id() -> str | None:
    """Reads a stable OS-level machine identifier that does not change with network adapters."""
    system = platform.system()

    if system == "Windows":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"SOFTWARE\Microsoft\Cryptography",
                0,
                winreg.KEY_READ | winreg.KEY_WOW64_64KEY,
            ) as key:
                value, _ = winreg.QueryValueEx(key, "MachineGuid")
                if value:
                    return str(value).strip()
        except Exception:
            pass

    elif system == "Linux":
        for path in (Path("/etc/machine-id"), Path("/var/lib/dbus/machine-id")):
            try:
                if path.exists():
                    val = path.read_text(encoding="utf-8").strip()
                    if val:
                        return val
            except Exception:
                continue

    elif system == "Darwin":
        try:
            out = subprocess.check_output(
                ["ioreg", "-rd1", "-c", "IOPlatformExpertDevice"],
                stderr=subprocess.DEVNULL,
            ).decode("utf-8", errors="ignore")
            match = re.search(r'"IOPlatformUUID"\s*=\s*"([^"]+)"', out)
            if match:
                return match.group(1).strip()
        except Exception:
            pass

    return None


def get_hardware_uuid() -> str:
    """Generates a stable device ID from the OS MachineGuid, falling back to MAC if unavailable."""
    raw_id = _read_os_machine_id()
    if raw_id:
        digest = hashlib.sha256(f"preflight:{raw_id}".encode("utf-8")).hexdigest()[:12]
        return f"dev-{digest}"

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
    user_name: str | None = None,
    user_email: str | None = None,
) -> str:
    """Registers this physical machine while preserving any existing device_id on reconfigure."""
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)

    existing_device_id = None
    existing_name = ""
    existing_email = ""
    if CONFIG_FILE.exists():
        try:
            existing_data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
            existing_device_id = (existing_data.get("device_id") or "").strip() or None
            existing_name = (existing_data.get("user_name") or "").strip()
            existing_email = (existing_data.get("user_email") or "").strip()
        except Exception:
            existing_device_id = None

    device_id = existing_device_id or get_hardware_uuid()
    device_name = socket.gethostname()
    os_type = platform.system()

    config = PreflightConfig(
        api_key=api_key,
        llm_provider=llm_provider,
        llm_model=llm_model,
        local_model=llm_model if llm_provider == "Local LLM (Ollama)" else "",
        user_name=existing_name if user_name is None else user_name.strip(),
        user_email=existing_email if user_email is None else user_email.strip(),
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
