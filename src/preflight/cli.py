import json
import shutil
import subprocess
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import messagebox, ttk

import ollama
import requests
import typer
from google import genai
from rich.console import Console
from rich.panel import Panel

from preflight.auth import login_user, register_device
from preflight.hook_runner import run_preflight_checks
from preflight.installer import install_git_hook

app = typer.Typer(
    add_completion=False,
    context_settings={"help_option_names": []},
)
console = Console()

SETUP_GUIDE_URL = "https://preflight-ai-setup-guide.netlify.app"

EMBEDDING_HINTS = ("embed", "bge-", "minilm", "rerank")
NON_TEXT_GEMINI_HINTS = ("embed", "imagen", "veo", "lyria", "tts", "transcribe", "live", "image", "robotics", "banana")

DEFAULT_GEMINI_MODELS = [
    "gemini-4-hydrogen",
    "gemini-3.5-flash-lite",
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-3.8-flash",
    "gemini-2.5-flash",
]

DEFAULT_GROK_MODELS = [
    "grok-4.7",
    "grok-4.6",
    "grok-4.5",
]


def _show_quickstart_panel() -> None:
    """Displays a single clean getting-started panel instead of multi-box CLI help."""
    body = (
        "[bold white]Get started in your Git repository:[/bold white]\n\n"
        "  [bold yellow]preflight init[/bold yellow]                 "
        "[dim]Run Setup Wizard & install the Git pre-push hook[/dim]\n\n"
        "[bold white]Other commands:[/bold white]\n"
        "  [cyan]preflight dashboard[/cyan]            "
        "[dim]Open your live Preflight Telemetry Dashboard[/dim]\n"
        "  [cyan]preflight init --reconfigure[/cyan]   "
        "[dim]Update AI provider, model, or Firebase keys[/dim]\n\n"
        f"[dim]Setup Guide & Firestore Rules:[/dim] [underline cyan]{SETUP_GUIDE_URL}[/underline cyan]"
    )
    console.print(
        Panel(
            body,
            title="[bold yellow]Preflight AI[/bold yellow]",
            subtitle="[dim]Autonomous Pre-Push Security Gates & Telemetry[/dim]",
            border_style="yellow",
            padding=(1, 2),
        )
    )


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    show_help: bool = typer.Option(
        False,
        "--help",
        "-h",
        is_eager=True,
        help="Show quick-start instructions.",
    ),
):
    """Shows a single clean quick-start panel when running `preflight` or `preflight --help`."""
    if show_help or ctx.invoked_subcommand is None:
        _show_quickstart_panel()
        raise typer.Exit()


def _get_git_global_value(key: str) -> str:
    """Reads a global Git config value (e.g. user.name / user.email) for setup prefill."""
    try:
        return subprocess.check_output(
            ["git", "config", "--global", "--get", key],
            stderr=subprocess.DEVNULL,
        ).decode("utf-8", errors="ignore").strip()
    except Exception:
        return ""


def get_installed_ollama_models() -> list[str]:
    """Dynamically reads chat-capable models installed in the user's local Ollama."""
    try:
        listed = ollama.list()
        raw_models = listed.get("models", []) if isinstance(listed, dict) else getattr(listed, "models", [])
        models = []
        for m in raw_models:
            name = (m.get("model") or m.get("name")) if isinstance(m, dict) else getattr(m, "model", None)
            size = (m.get("size", 0) if isinstance(m, dict) else getattr(m, "size", 0)) or 0
            if name and not any(hint in name.lower() for hint in EMBEDDING_HINTS):
                models.append((size, name))
        models.sort(key=lambda item: item[0])
        return [name for _, name in models]
    except Exception:
        return []


def fetch_gemini_models(api_key: str) -> list[str]:
    """Fetches available text/code Gemini models for the provided API key."""
    client = genai.Client(api_key=api_key)
    models = []
    for m in client.models.list():
        name = (getattr(m, "name", "") or "").strip()
        if name.startswith("models/"):
            name = name[len("models/") :]
        if not name or not name.startswith("gemini-"):
            continue
        if any(hint in name.lower() for hint in NON_TEXT_GEMINI_HINTS):
            continue
        actions = getattr(m, "supported_actions", None) or getattr(m, "supported_generation_methods", None) or []
        if actions and not any("generateContent" in str(a) for a in actions):
            continue
        models.append(name)
    return sorted(set(models), reverse=True) or list(DEFAULT_GEMINI_MODELS)


def fetch_grok_models(api_key: str) -> list[str]:
    """Fetches available language models from the xAI/Grok API for the provided key."""
    headers = {"Authorization": f"Bearer {api_key}"}
    resp = requests.get("https://api.x.ai/v1/language-models", headers=headers, timeout=10)
    if resp.status_code != 200:
        resp = requests.get("https://api.x.ai/v1/models", headers=headers, timeout=10)
    resp.raise_for_status()
    payload = resp.json()
    items = payload.get("models") or payload.get("data") or []
    models = [
        item["id"]
        for item in items
        if isinstance(item, dict)
        and item.get("id")
        and not any(skip in item["id"].lower() for skip in ("image", "video", "voice", "embed"))
    ]
    return sorted(set(models), reverse=True) or list(DEFAULT_GROK_MODELS)


def launch_setup_wizard(existing_config: dict | None = None, existing_firebase: dict | None = None) -> dict:
    """Launches a unified Tkinter window to collect LLM provider/model and Firebase credentials."""
    config_data = {}
    existing_config = existing_config or {}
    existing_firebase = existing_firebase or {}

    saved_provider = existing_config.get("llm_provider", "Gemini")
    if saved_provider not in {"Gemini", "Grok", "Local LLM (Ollama)"}:
        saved_provider = "Gemini"
    saved_model = existing_config.get("llm_model") or existing_config.get("local_model") or ""
    saved_key = existing_config.get("api_key", "")
    saved_name = (existing_config.get("user_name") or _get_git_global_value("user.name")).strip()
    saved_email = (existing_config.get("user_email") or _get_git_global_value("user.email")).strip()
    if saved_key == "mock_key_for_now":
        saved_key = ""

    provider_models = {
        "Gemini": list(DEFAULT_GEMINI_MODELS),
        "Grok": list(DEFAULT_GROK_MODELS),
        "Local LLM (Ollama)": get_installed_ollama_models(),
    }

    root = tk.Tk()
    root.title("Preflight AI - Workspace Setup")
    root.geometry("540x755")
    root.configure(bg="#121318")
    root.attributes("-topmost", True)
    root.eval("tk::PlaceWindow . center")

    frame = tk.Frame(root, bg="#1e1f25", bd=2, relief="flat")
    frame.pack(fill="both", expand=True, padx=20, pady=16)

    # --- CLICKABLE SETUP GUIDE BANNER ---
    guide_banner = tk.Frame(
        frame,
        bg="#13161c",
        highlightbackground="#eab308",
        highlightthickness=1,
        cursor="hand2",
    )
    guide_banner.pack(fill="x", pady=(0, 14))

    guide_label = tk.Label(
        guide_banner,
        text="Need help with Firebase keys or Firestore Rules?  Open Setup Guide ↗",
        fg="#facc15",
        bg="#13161c",
        font=("Inter", 9, "bold underline"),
        cursor="hand2",
        pady=8,
    )
    guide_label.pack(fill="x")

    def open_setup_guide(_event=None):
        webbrowser.open(SETUP_GUIDE_URL)

    def _on_guide_enter(_event=None):
        guide_banner.configure(bg="#21252f")
        guide_label.configure(bg="#21252f", fg="#fde047")

    def _on_guide_leave(_event=None):
        guide_banner.configure(bg="#13161c")
        guide_label.configure(bg="#13161c", fg="#facc15")

    guide_banner.bind("<Button-1>", open_setup_guide)
    guide_label.bind("<Button-1>", open_setup_guide)
    guide_banner.bind("<Enter>", _on_guide_enter)
    guide_banner.bind("<Leave>", _on_guide_leave)
    guide_label.bind("<Enter>", _on_guide_enter)
    guide_label.bind("<Leave>", _on_guide_leave)

    # --- 1. DEVELOPER PROFILE ---
    tk.Label(frame, text="1. Developer Profile", fg="#c0c1ff", bg="#1e1f25", font=("Inter", 11, "bold")).pack(anchor="w", pady=(0, 8))

    name_frame = tk.Frame(frame, bg="#1e1f25")
    name_frame.pack(fill="x", pady=4)
    tk.Label(name_frame, text="Full Name", fg="#e3e1e9", bg="#1e1f25", font=("Inter", 9, "bold"), width=20, anchor="w").pack(side="left")
    user_name_entry = tk.Entry(name_frame, bg="#0d0e13", fg="#c0c1ff", insertbackground="#c0c1ff", font=("JetBrains Mono", 9), bd=1, relief="solid")
    user_name_entry.pack(side="left", fill="x", expand=True, padx=5)
    if saved_name:
        user_name_entry.insert(0, saved_name)

    email_frame = tk.Frame(frame, bg="#1e1f25")
    email_frame.pack(fill="x", pady=4)
    tk.Label(email_frame, text="Email Address", fg="#e3e1e9", bg="#1e1f25", font=("Inter", 9, "bold"), width=20, anchor="w").pack(side="left")
    user_email_entry = tk.Entry(email_frame, bg="#0d0e13", fg="#c0c1ff", insertbackground="#c0c1ff", font=("JetBrains Mono", 9), bd=1, relief="solid")
    user_email_entry.pack(side="left", fill="x", expand=True, padx=5)
    if saved_email:
        user_email_entry.insert(0, saved_email)

    # --- 2. LLM ENGINE SETUP ---
    tk.Label(frame, text="2. AI Engine Configuration", fg="#c0c1ff", bg="#1e1f25", font=("Inter", 11, "bold")).pack(anchor="w", pady=(12, 8))

    # Provider Dropdown
    provider_frame = tk.Frame(frame, bg="#1e1f25")
    provider_frame.pack(fill="x", pady=5)
    tk.Label(provider_frame, text="AI Provider", fg="#e3e1e9", bg="#1e1f25", font=("Inter", 9, "bold"), width=20, anchor="w").pack(side="left")

    provider_var = tk.StringVar(value=saved_provider)
    provider_dropdown = ttk.Combobox(
        provider_frame,
        textvariable=provider_var,
        values=["Gemini", "Grok", "Local LLM (Ollama)"],
        state="readonly",
    )
    provider_dropdown.pack(side="left", fill="x", expand=True, padx=5)

    # API Key Input (Cloud providers)
    key_frame = tk.Frame(frame, bg="#1e1f25")
    key_frame.pack(fill="x", pady=5)
    tk.Label(key_frame, text="API Key (Cloud only)", fg="#e3e1e9", bg="#1e1f25", font=("Inter", 9, "bold"), width=20, anchor="w").pack(side="left")
    llm_key_entry = tk.Entry(key_frame, show="*", bg="#0d0e13", fg="#c0c1ff", insertbackground="#c0c1ff", font=("JetBrains Mono", 9), bd=1, relief="solid")
    llm_key_entry.pack(side="left", fill="x", expand=True, padx=5)
    if saved_key:
        llm_key_entry.insert(0, saved_key)

    # Model Dropdown + Refresh Button (Explicit user choice, no auto-selection)
    model_frame = tk.Frame(frame, bg="#1e1f25")
    model_frame.pack(fill="x", pady=5)
    tk.Label(model_frame, text="LLM Model", fg="#e3e1e9", bg="#1e1f25", font=("Inter", 9, "bold"), width=20, anchor="w").pack(side="left")

    model_var = tk.StringVar(value="")
    model_dropdown = ttk.Combobox(
        model_frame,
        textvariable=model_var,
        values=[],
        state="normal",
    )
    model_dropdown.pack(side="left", fill="x", expand=True, padx=(5, 4))

    def refresh_models():
        provider = provider_var.get()
        if provider == "Local LLM (Ollama)":
            models = get_installed_ollama_models()
            provider_models[provider] = models
            model_dropdown["values"] = models
            if not models:
                messagebox.showwarning(
                    "No Ollama Models Found",
                    "No chat-capable local Ollama models were detected. Start Ollama or run `ollama pull <model>` and click Refresh.",
                    parent=root,
                )
            return

        api_key = llm_key_entry.get().strip()
        if not api_key:
            messagebox.showerror("API Key Required", f"Enter your {provider} API Key first to fetch available models.", parent=root)
            return

        try:
            models = fetch_gemini_models(api_key) if provider == "Gemini" else fetch_grok_models(api_key)
            provider_models[provider] = models
            model_dropdown["values"] = models
            messagebox.showinfo("Models Updated", f"Loaded {len(models)} available {provider} models into the dropdown.", parent=root)
        except Exception as exc:
            messagebox.showerror("Fetch Failed", f"Could not fetch live {provider} models: {exc}", parent=root)

    refresh_btn = tk.Button(
        model_frame,
        text="Refresh",
        fg="#e3e1e9",
        bg="#34343a",
        font=("Inter", 8, "bold"),
        padx=8,
        pady=3,
        bd=0,
        cursor="hand2",
        command=refresh_models,
    )
    refresh_btn.pack(side="right", padx=(0, 5))

    def sync_provider_fields(_event=None):
        provider = provider_var.get()
        if provider == "Local LLM (Ollama)":
            provider_models[provider] = get_installed_ollama_models()
            llm_key_entry.config(state="disabled")
        else:
            llm_key_entry.config(state="normal")

        choices = list(provider_models.get(provider, []))
        # Preserve the user's saved model only when viewing their previously saved provider
        if provider == saved_provider and saved_model:
            if saved_model not in choices:
                choices.insert(0, saved_model)
            model_dropdown["values"] = choices
            model_var.set(saved_model)
        else:
            model_dropdown["values"] = choices
            if model_var.get() not in choices:
                model_var.set("")

    provider_dropdown.bind("<<ComboboxSelected>>", sync_provider_fields)
    sync_provider_fields()

    # --- 3. FIREBASE SETUP ---
    tk.Label(frame, text="3. Private Telemetry DB (Firebase)", fg="#c0c1ff", bg="#1e1f25", font=("Inter", 11, "bold")).pack(anchor="w", pady=(14, 8))

    fb_fields = [
        ("Firebase API Key", "apiKey"),
        ("Firebase Project ID", "projectId"),
        ("Firebase Sender ID", "messagingSenderId"),
        ("Firebase App ID", "appId"),
    ]

    fb_entries = {}
    for label_text, key_name in fb_fields:
        row = tk.Frame(frame, bg="#1e1f25")
        row.pack(fill="x", pady=5)
        tk.Label(row, text=label_text, fg="#e3e1e9", bg="#1e1f25", font=("Inter", 9, "bold"), width=20, anchor="w").pack(side="left")
        entry = tk.Entry(row, bg="#0d0e13", fg="#c0c1ff", insertbackground="#c0c1ff", font=("JetBrains Mono", 9), bd=1, relief="solid")
        entry.pack(side="left", fill="x", expand=True, padx=5)
        if existing_firebase.get(key_name):
            entry.insert(0, str(existing_firebase[key_name]))
        fb_entries[key_name] = entry

    def on_submit():
        provider = provider_var.get()
        llm_key = llm_key_entry.get().strip()
        selected_model = model_var.get().strip()
        user_name = user_name_entry.get().strip()
        user_email = user_email_entry.get().strip()

        if not user_name:
            messagebox.showerror("Error", "Please enter your name for the developer profile.", parent=root)
            return

        if provider != "Local LLM (Ollama)" and not llm_key:
            messagebox.showerror("Error", f"An API Key is required for {provider}.", parent=root)
            return

        if not selected_model:
            messagebox.showerror("Error", f"Please choose an LLM model for {provider} from the dropdown.", parent=root)
            return

        if provider == "Local LLM (Ollama)":
            installed = get_installed_ollama_models()
            if installed and selected_model not in installed and f"{selected_model}:latest" not in installed:
                messagebox.showerror(
                    "Model Not Installed",
                    f"'{selected_model}' was not found in local Ollama. Pick an installed model from the dropdown or run `ollama pull {selected_model}`.",
                    parent=root,
                )
                return

        for _, ent in fb_entries.items():
            if not ent.get().strip():
                messagebox.showerror("Error", "All Firebase fields are required for private telemetry.", parent=root)
                return

        config_data["llm_provider"] = provider
        config_data["llm_api_key"] = llm_key if provider != "Local LLM (Ollama)" else ""
        config_data["llm_model"] = selected_model
        config_data["firebase"] = {k: v.get().strip() for k, v in fb_entries.items()}
        config_data["user_name"] = user_name
        config_data["user_email"] = user_email

        root.destroy()

    def on_cancel():
        root.destroy()

    # --- BUTTONS ---
    btn_frame = tk.Frame(frame, bg="#1e1f25")
    btn_frame.pack(fill="x", pady=(16, 4))
    tk.Button(btn_frame, text="Cancel", fg="#ffffff", bg="#34343a", font=("Inter", 10, "bold"), width=12, pady=6, bd=0, cursor="hand2", command=on_cancel).pack(side="left", padx=5)
    tk.Button(btn_frame, text="Save & Connect", fg="#1000a9", bg="#4cd7f6", font=("Inter", 10, "bold"), width=15, pady=6, bd=0, cursor="hand2", command=on_submit).pack(side="right", padx=5)

    root.mainloop()
    return config_data


@app.command(context_settings={"help_option_names": ["-h", "--help"]})
def init(
    reconfigure: bool = typer.Option(
        False,
        "--reconfigure",
        help="Re-run the Setup Wizard to switch AI provider, LLM model, or Firebase settings.",
    )
):
    """One-Step Setup: Choose AI engine & model, connect DB, and install Git hook."""
    console.print("\n[bold cyan]Initializing Preflight AI Workspace...[/bold cyan]")

    config_dir = Path.home() / ".preflight"
    config_dir.mkdir(exist_ok=True)

    config_path = config_dir / "config.json"
    fb_config_path = config_dir / "firebase.json"

    if reconfigure or not config_path.exists() or not fb_config_path.exists():
        console.print("[yellow]Launching Setup Wizard UI...[/yellow]")

        existing_config = {}
        if config_path.exists():
            try:
                existing_config = json.loads(config_path.read_text(encoding="utf-8"))
            except Exception:
                existing_config = {}

        existing_firebase = {}
        if fb_config_path.exists():
            try:
                existing_firebase = json.loads(fb_config_path.read_text(encoding="utf-8"))
            except Exception:
                existing_firebase = {}

        setup_data = launch_setup_wizard(
            existing_config=existing_config,
            existing_firebase=existing_firebase,
        )

        if not setup_data:
            console.print("[bold red]✘ Setup cancelled. Preflight AI requires configuration to operate.[/bold red]")
            raise typer.Exit(code=1)

        auth_key = setup_data["llm_api_key"] if setup_data["llm_api_key"] else "local-bypass-key"
        user_id = login_user(auth_key)
        device_id = register_device(
            user_id=user_id,
            api_key=setup_data["llm_api_key"],
            llm_provider=setup_data["llm_provider"],
            llm_model=setup_data["llm_model"],
            user_name=setup_data["user_name"],
            user_email=setup_data["user_email"],
        )
        console.print(f"[green]✔ Authenticated! Device ID: {device_id}[/green]")
        console.print(f"[green]✔ AI Engine set to: {setup_data['llm_provider']} ({setup_data['llm_model']})[/green]")

        with open(fb_config_path, "w", encoding="utf-8") as f:
            json.dump(setup_data["firebase"], f, indent=4)
        console.print("[green]✔ Private database linked successfully.[/green]")
    else:
        console.print("[green]✔ Workspace already configured. (Use `preflight init --reconfigure` to change provider or model.)[/green]")

    console.print("\n[dim]Scanning local Git repository...[/dim]")
    try:
        install_git_hook()
        console.print("[bold green]✔ Pre-push hook injected successfully![/bold green]")
        console.print("[cyan]Your repository is now secured by Preflight AI.[/cyan]\n")
    except Exception as e:
        console.print(f"[bold red]✘ Hook installation failed: {e}[/bold red]")
        raise typer.Exit(code=1)

    open_dash = typer.confirm("Do you want to open your live dashboard now?", default=True)
    if open_dash:
        dashboard()


@app.command(name="run-hook", hidden=True)
def run_hook():
    """Internal command triggered automatically by Git. Hidden from help menu."""
    try:
        run_preflight_checks()
    except typer.Exit:
        raise
    except Exception as e:
        console.print(f"[red]Preflight Error: {e}[/red]")
        raise typer.Exit(code=1)


def _sync_dashboard_assets(src_assets: Path, dst_assets: Path) -> None:
    """Copies logo and scroll-animation assets to ~/.preflight/assets when missing or updated."""
    if not src_assets.exists():
        return
    for src_file in src_assets.rglob("*"):
        if not src_file.is_file():
            continue
        rel = src_file.relative_to(src_assets)
        dst_file = dst_assets / rel
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        if not dst_file.exists() or dst_file.stat().st_size != src_file.stat().st_size:
            shutil.copy2(src_file, dst_file)


@app.command(context_settings={"help_option_names": ["-h", "--help"]})
def dashboard():
    """Opens the live Preflight Telemetry Dashboard."""
    preflight_dir = Path.home() / ".preflight"
    fb_config_path = preflight_dir / "firebase.json"

    if not fb_config_path.exists():
        console.print("[red]✘ Database not configured. Please run `preflight init` first.[/red]")
        raise typer.Exit(code=1)

    with open(fb_config_path, "r", encoding="utf-8") as f:
        fb_config = json.load(f)

    template_dir = Path(__file__).parent / "templates"
    template_path = template_dir / "dashboard.html"

    if not template_path.exists():
        console.print("[red]✘ Dashboard template not found in installation.[/red]")
        raise typer.Exit(code=1)

    _sync_dashboard_assets(template_dir / "assets", preflight_dir / "assets")

    with open(template_path, "r", encoding="utf-8") as f:
        html = f.read()

    logs_path = preflight_dir / "logs.json"
    logs_data = "[]"
    if logs_path.exists():
        try:
            with open(logs_path, "r", encoding="utf-8") as f:
                logs_data = f.read()
        except Exception:
            logs_data = "[]"

    safe_config = {}
    config_path = preflight_dir / "config.json"
    if config_path.exists():
        try:
            raw_cfg = json.loads(config_path.read_text(encoding="utf-8"))
            safe_config = {
                "user_id": raw_cfg.get("user_id", ""),
                "user_name": (raw_cfg.get("user_name") or _get_git_global_value("user.name")).strip(),
                "user_email": (raw_cfg.get("user_email") or _get_git_global_value("user.email")).strip(),
                "device_id": raw_cfg.get("device_id", ""),
                "device_name": raw_cfg.get("device_name", ""),
                "os_type": raw_cfg.get("os_type", ""),
                "llm_provider": raw_cfg.get("llm_provider", ""),
                "llm_model": raw_cfg.get("llm_model") or raw_cfg.get("local_model") or "",
            }
        except Exception:
            safe_config = {}

    html = html.replace("YOUR_API_KEY_HERE", fb_config.get("apiKey", ""))
    html = html.replace("YOUR_PROJECT_ID", fb_config.get("projectId", ""))
    html = html.replace("YOUR_SENDER_ID", fb_config.get("messagingSenderId", ""))
    html = html.replace("YOUR_APP_ID", fb_config.get("appId", ""))
    html = html.replace("window.INJECTED_LOCAL_LOGS = []; // WILL BE REPLACED BY PYTHON", f"window.INJECTED_LOCAL_LOGS = {logs_data};")
    html = html.replace("window.PREFLIGHT_LOCAL_CONFIG = {}; // WILL BE REPLACED BY PYTHON", f"window.PREFLIGHT_LOCAL_CONFIG = {json.dumps(safe_config)};")

    live_path = preflight_dir / "live_dashboard.html"
    with open(live_path, "w", encoding="utf-8") as f:
        f.write(html)

    if logs_path.exists():
        logs_path.unlink()

    console.print("[cyan]Launching Private Telemetry Dashboard...[/cyan]")
    webbrowser.open(f"file://{live_path.absolute()}")


if __name__ == "__main__":
    app()
