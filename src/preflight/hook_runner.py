import datetime
import json
import logging
import os
import random
import re
import shutil
import subprocess
import tkinter as tk
import warnings
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")

import joblib
import requests
import typer
from google import genai
from huggingface_hub import hf_hub_download
from pydantic import BaseModel
from rich.console import Console
from sklearn.exceptions import InconsistentVersionWarning

# Local imports
from preflight.auth import load_config

logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
console = Console()

# --- Remote MLOps Model Configuration ---
HF_MODEL_REPO = os.getenv("PREFLIGHT_HF_MODEL_REPO", "Aaryan-Chavan/preflight-security-ml")
HF_VERSION_URL = f"https://huggingface.co/{HF_MODEL_REPO}/raw/main/version.txt"
LOCAL_MODEL_DIR = Path.home() / ".preflight" / "models"
LOCAL_MODEL_PATH = LOCAL_MODEL_DIR / "security_model.pkl"
LOCAL_VERSION_PATH = LOCAL_MODEL_DIR / "version.txt"

EXT_TO_LANG = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".go": "go",
    ".java": "java",
}


class AIResult(BaseModel):
    risk_level: str
    confidence_percentage: int
    ai_recommendation: str
    ai_summary: str


def get_git_branch() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown-branch"


def get_git_commit_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return f"{random.randint(1000000, 9999999):x}"


def get_git_diff() -> str:
    """Reads staged diff first; falls back to unpushed commits for pre-push execution."""
    commands = [
        ["git", "diff", "--cached", "--unified=0"],
        ["git", "diff", "@{u}..HEAD", "--unified=0"],
        ["git", "show", "HEAD", "--format=", "--unified=0"],
    ]
    for cmd in commands:
        try:
            diff = subprocess.check_output(cmd, stderr=subprocess.DEVNULL).decode("utf-8", errors="replace").strip()
            if diff:
                return diff
        except Exception:
            continue
    return ""


def get_git_repo_name() -> str:
    try:
        url = subprocess.check_output(
            ["git", "config", "--get", "remote.origin.url"], stderr=subprocess.DEVNULL
        ).decode().strip()
        if url.endswith(".git"):
            url = url[:-4]
        return url.split("/")[-1]
    except Exception:
        return "preflight-ai"


def detect_language(file_path: str) -> str:
    suffix = Path(file_path.strip()).suffix.lower()
    return EXT_TO_LANG.get(suffix, "unknown")


def extract_diff_hunks(diff_text: str, chunk_lines: int = 4) -> list[tuple[str, str]]:
    """
    Extracts (language, added_code_chunk) pairs from a unified git diff so
    1-line vulnerabilities are not diluted by hundreds of safe lines.
    """
    if not diff_text.strip():
        return []

    hunks: list[tuple[str, str]] = []
    current_lang = "unknown"
    current_lines: list[str] = []

    def flush_lines():
        if not current_lines:
            return
        for idx in range(0, len(current_lines), chunk_lines):
            snippet = "\n".join(current_lines[idx : idx + chunk_lines]).strip()
            if len(snippet) >= 6:
                hunks.append((current_lang, snippet))
        current_lines.clear()

    is_unified_diff = ("diff --git " in diff_text) or ("+++ b/" in diff_text) or ("\n@@ " in diff_text)
    if not is_unified_diff:
        # Direct code snippet fallback (useful for unit tests)
        cleaned = [ln.strip() for ln in diff_text.splitlines() if ln.strip()]
        for idx in range(0, len(cleaned), chunk_lines):
            snippet = "\n".join(cleaned[idx : idx + chunk_lines])
            if len(snippet) >= 6:
                hunks.append(("unknown", snippet))
        return hunks

    for line in diff_text.splitlines():
        if line.startswith("+++ b/"):
            flush_lines()
            current_lang = detect_language(line[6:])
        elif line.startswith("@@ "):
            flush_lines()
        elif line.startswith("+") and not line.startswith("+++"):
            added = line[1:].strip()
            if not added or added.startswith("#") or added.startswith("//"):
                continue
            current_lines.append(added)

    flush_lines()
    return hunks


def load_or_update_ml_model():
    """
    Checks Hugging Face version.txt with a 2s timeout. Downloads security_model.pkl
    only when a newer version is published; otherwise runs offline from local cache.
    """
    LOCAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    local_version = LOCAL_VERSION_PATH.read_text(encoding="utf-8").strip() if LOCAL_VERSION_PATH.exists() else None
    remote_version = None

    try:
        resp = requests.get(HF_VERSION_URL, timeout=2.0)
        if resp.status_code == 200:
            candidate = resp.text.strip()
            if re.match(r"^\d+\.\d+\.\d+$", candidate):
                remote_version = candidate
    except Exception:
        pass  # Offline or slow network — silently use cached model

    needs_download = (not LOCAL_MODEL_PATH.exists()) or (
        remote_version is not None and remote_version != local_version
    )

    if needs_download:
        try:
            ver_label = remote_version or "latest"
            console.print(f"[dim]Syncing Preflight ML weights ({ver_label}) from Hugging Face...[/dim]")
            cached_path = hf_hub_download(
                repo_id=HF_MODEL_REPO,
                filename="security_model.pkl",
                repo_type="model",
            )
            shutil.copy2(cached_path, LOCAL_MODEL_PATH)
            if remote_version:
                LOCAL_VERSION_PATH.write_text(remote_version + "\n", encoding="utf-8")
                local_version = remote_version
            else:
                local_version = local_version or "1.0.0"
        except Exception as exc:
            console.print(f"[yellow]Model sync skipped ({exc}). Using local fallback.[/yellow]")

    if LOCAL_MODEL_PATH.exists():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", InconsistentVersionWarning)
                model = joblib.load(LOCAL_MODEL_PATH)
            return model, (local_version or "cached")
        except Exception as exc:
            console.print(f"[yellow]Failed to load cached ML model ({exc}). Using heuristics.[/yellow]")

    return None, "heuristic-fallback"


def run_local_ml_model(diff_text: str) -> dict:
    if not diff_text:
        return {"ml_risk": "LOW", "confidence": 100, "model_version": "none", "risky_probability": 0.0}

    hunks = extract_diff_hunks(diff_text)
    if not hunks:
        return {"ml_risk": "LOW", "confidence": 100, "model_version": "none", "risky_probability": 0.0}

    model, model_version = load_or_update_ml_model()

    if model is not None:
        console.print(f"[dim]Running local ML inference (v{model_version} across {len(hunks)} diff hunk(s))...[/dim]")
        inputs = [f"{lang} {code}" for lang, code in hunks]
        probs = model.predict_proba(inputs)
        classes = list(model.classes_)
        risky_idx = classes.index("RISKY") if "RISKY" in classes else 0

        risky_scores = [float(row[risky_idx]) for row in probs]
        max_idx = max(range(len(risky_scores)), key=lambda i: risky_scores[i])
        max_risky_prob = risky_scores[max_idx]
        flagged_snippet = hunks[max_idx][1]

        if max_risky_prob >= 0.75:
            ml_risk = "HIGH"
            confidence = int(round(max_risky_prob * 100))
        elif max_risky_prob >= 0.45:
            ml_risk = "MEDIUM"
            confidence = int(round(max_risky_prob * 100))
        else:
            ml_risk = "LOW"
            confidence = int(round((1.0 - max_risky_prob) * 100))

        return {
            "ml_risk": ml_risk,
            "confidence": max(1, min(100, confidence)),
            "model_version": model_version,
            "risky_probability": round(max_risky_prob, 4),
            "flagged_snippet": flagged_snippet[:240],
        }

    # Offline fallback when no local .pkl has been cached yet
    console.print("[dim]Executing offline ML heuristics...[/dim]")
    lowered = diff_text.lower()
    if any(tok in lowered for tok in ("password", "secret", "eval(", "os.system(", "shell=true")):
        return {"ml_risk": "HIGH", "confidence": 90, "model_version": "heuristic-fallback", "risky_probability": 0.9}
    return {"ml_risk": "LOW", "confidence": 92, "model_version": "heuristic-fallback", "risky_probability": 0.08}


def run_cloud_llm(diff_text: str, api_key: str, ml_baseline: dict) -> AIResult:
    if not diff_text:
        return AIResult(
            risk_level="LOW",
            confidence_percentage=100,
            ai_recommendation="No code changes detected.",
            ai_summary="The commit contains no modified files or diff content to analyze.",
        )

    ml_risk = ml_baseline.get("ml_risk", "LOW")
    ml_conf = ml_baseline.get("confidence", 90)
    ml_ver = ml_baseline.get("model_version", "unknown")
    flagged = ml_baseline.get("flagged_snippet", "")

    if api_key == "mock_key_for_now" or not api_key:
        if ml_risk == "HIGH":
            return AIResult(
                risk_level="HIGH",
                confidence_percentage=ml_conf,
                ai_recommendation=f"High-risk security pattern detected by local ML model (v{ml_ver}). Review before pushing.",
                ai_summary=(
                    f"Local ML model v{ml_ver} flagged a high-risk code hunk ({ml_conf}% confidence). "
                    f"Top suspicious snippet: {flagged or 'See git diff.'} "
                    "Remove hardcoded credentials, injection vectors, or unsafe execution calls before pushing."
                ),
            )
        if ml_risk == "MEDIUM":
            return AIResult(
                risk_level="MEDIUM",
                confidence_percentage=ml_conf,
                ai_recommendation=f"Moderate security risk flagged by local ML model (v{ml_ver}). Verify the changed hunk.",
                ai_summary=(
                    f"Local ML model v{ml_ver} scored a changed code hunk as moderate risk ({ml_conf}% confidence). "
                    f"Top snippet to double-check: {flagged or 'See git diff.'}"
                ),
            )
        return AIResult(
            risk_level="LOW",
            confidence_percentage=ml_conf,
            ai_recommendation=f"All Security Gates Passed (Local ML v{ml_ver}).",
            ai_summary=(
                f"Local ML model v{ml_ver} analyzed the outgoing diff hunks and found no high-risk security patterns."
            ),
        )

    try:
        client = genai.Client(api_key=api_key)

        prompt = f"""
        You are Preflight AI, an autonomous pre-commit security agent.
        Analyze this git diff and return ONLY a strict JSON object with no markdown formatting.

        The local ML model (v{ml_ver}) already scored this diff as {ml_risk} risk with {ml_conf}% confidence.
        Top ML-flagged hunk (if any): {flagged}
        Factor this baseline into your deep semantic analysis.

        Analyze for: Hardcoded secrets, command/SQL injection, unsafe deserialization, XSS, unhandled promise rejections, and memory leaks.

        JSON Format Required:
        {{
            "risk_level": "LOW" | "MEDIUM" | "HIGH",
            "confidence_percentage": 0-100,
            "ai_recommendation": "A concise 2-sentence explanation of the risk or why it passed.",
            "ai_summary": "A detailed, natural language summary explaining the findings, potential impact, and suggested remediations."
        }}

        Git Diff:
        {diff_text[:12000]}
        """
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        raw = (response.text or "").strip()
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[-1]
        if raw.endswith("```"):
            raw = raw.rsplit("```", 1)[0]
        result = json.loads(raw.strip())
        return AIResult(**result)
    except Exception as e:
        console.print(f"[yellow]LLM Analysis failed: {e}. Falling back to local ML model (v{ml_ver}).[/yellow]")
        return AIResult(
            risk_level=ml_risk,
            confidence_percentage=ml_conf,
            ai_recommendation=f"LLM API unreachable. Score based on local ML model (v{ml_ver}).",
            ai_summary=(
                f"The cloud LLM request failed, so this assessment uses local ML model v{ml_ver} "
                f"({ml_risk} risk at {ml_conf}% confidence). Top analyzed snippet: {flagged or 'N/A'}"
            ),
        )


def save_local_telemetry(config, branch: str, ai_result: AIResult, commit_hash: str, user_decision: str):
    """Saves commit execution telemetry locally to avoid needing serviceAccountKey.json"""
    preflight_dir = Path.home() / ".preflight"
    preflight_dir.mkdir(exist_ok=True)
    logs_path = preflight_dir / "logs.json"

    logs = []
    if logs_path.exists():
        try:
            with open(logs_path, "r", encoding="utf-8") as f:
                logs = json.load(f)
        except Exception:
            logs = []

    payload = {
        "report_id": commit_hash,
        "user_id": getattr(config, "user_id", "local-user"),
        "device_id": getattr(config, "device_id", "local-device"),
        "project_name": get_git_repo_name(),
        "branch": branch,
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "user_decision": user_decision,
        "popup": {
            "risk_level": ai_result.risk_level,
            "confidence_percentage": ai_result.confidence_percentage,
            "ai_recommendation": ai_result.ai_recommendation,
            "ai_summary": ai_result.ai_summary,
        },
    }

    logs.insert(0, payload)
    if len(logs) > 50:
        logs = logs[:50]

    with open(logs_path, "w", encoding="utf-8") as f:
        json.dump(logs, f, indent=4)

    console.print(f"[cyan]Telemetry logged locally (Decision: {user_decision}).[/cyan]")


def display_interactive_popup(ai_result: AIResult, branch: str = "main") -> str:
    """Launches a native graphical window with clickable buttons and an expandable AI summary."""
    decision_container = {"result": "CANCELLED"}

    root = tk.Tk()
    root.title("Preflight AI Code Review")
    root.geometry("480x380")
    root.configure(bg="#121318")
    root.attributes("-topmost", True)

    frame = tk.Frame(root, bg="#1e1f25", bd=2, relief="flat")
    frame.pack(fill="both", expand=True, padx=15, pady=15)

    title_label = tk.Label(frame, text="▲ Preflight AI Code Review", fg="#c0c1ff", bg="#1e1f25", font=("Inter", 12, "bold"))
    title_label.pack(anchor="w", padx=10, pady=10)

    risk_color = "#ffb4ab" if ai_result.risk_level == "HIGH" else ("#ffd866" if ai_result.risk_level == "MEDIUM" else "#34d399")

    info_frame = tk.Frame(frame, bg="#1e1f25")
    info_frame.pack(fill="x", padx=10, pady=5)

    tk.Label(info_frame, text="Risk Level:", fg="#908fa0", bg="#1e1f25", font=("Inter", 10)).grid(row=0, column=0, sticky="w", pady=2)
    tk.Label(info_frame, text=f"{ai_result.risk_level} RISK", fg=risk_color, bg="#1e1f25", font=("Inter", 10, "bold")).grid(row=0, column=1, sticky="w", padx=10, pady=2)

    tk.Label(info_frame, text="AI Confidence:", fg="#908fa0", bg="#1e1f25", font=("Inter", 10)).grid(row=1, column=0, sticky="w", pady=2)
    tk.Label(info_frame, text=f"{ai_result.confidence_percentage}%", fg="#e3e1e9", bg="#1e1f25", font=("Inter", 10, "bold")).grid(row=1, column=1, sticky="w", padx=10, pady=2)

    tk.Label(info_frame, text="Target Branch:", fg="#908fa0", bg="#1e1f25", font=("Inter", 10)).grid(row=2, column=0, sticky="w", pady=2)
    tk.Label(info_frame, text=branch, fg="#c0c1ff", bg="#1e1f25", font=("Inter", 10, "bold")).grid(row=2, column=1, sticky="w", padx=10, pady=2)

    summary_frame = tk.Frame(frame, bg="#1e1f25")
    summary_frame.pack(fill="x", padx=10, pady=10)

    text_box_frame = tk.Frame(frame, bg="#121318")
    summary_text = tk.Text(text_box_frame, height=5, wrap="word", bg="#0d0e13", fg="#e3e1e9", font=("JetBrains Mono", 9), bd=0, relief="flat")
    summary_text.insert("1.0", ai_result.ai_summary)
    summary_text.config(state="disabled")

    def toggle_summary():
        if text_box_frame.winfo_ismapped():
            text_box_frame.pack_forget()
            toggle_btn.config(text="▼ Show AI Summary")
        else:
            text_box_frame.pack(fill="x", padx=10, pady=5)
            summary_text.pack(fill="both", padx=5, pady=5)
            toggle_btn.config(text="▲ Hide AI Summary")

    toggle_btn = tk.Button(summary_frame, text="▼ Show AI Summary", fg="#4cd7f6", bg="#1e1f25", activebackground="#1e1f25", activeforeground="#4cd7f6", bd=0, font=("Inter", 9, "bold"), cursor="hand2", command=toggle_summary)
    toggle_btn.pack(anchor="w")

    btn_frame = tk.Frame(frame, bg="#1e1f25")
    btn_frame.pack(fill="x", padx=10, pady=15)

    def on_continue():
        decision_container["result"] = "CONTINUED"
        root.destroy()

    def on_cancel():
        decision_container["result"] = "CANCELLED"
        root.destroy()

    cancel_btn = tk.Button(btn_frame, text="Cancel Push", fg="#ffffff", bg="#34343a", activebackground="#464554", activeforeground="#ffffff", font=("Inter", 10, "bold"), width=15, pady=8, bd=0, cursor="hand2", command=on_cancel)
    cancel_btn.pack(side="left", padx=5)

    continue_btn = tk.Button(btn_frame, text="Continue Push", fg="#1000a9", bg="#34d399", activebackground="#059669", activeforeground="#ffffff", font=("Inter", 10, "bold"), width=15, pady=8, bd=0, cursor="hand2", command=on_continue)
    continue_btn.pack(side="right", padx=5)

    root.mainloop()
    return decision_container["result"]


def run_preflight_checks():
    console.print("\n[bold cyan]Initializing Preflight AI Security Gates...[/bold cyan]")

    config = load_config()
    branch = get_git_branch()
    diff = get_git_diff()
    commit_hash = get_git_commit_hash()

    console.print(f"Analyzing push to branch: [bold]{branch}[/bold]")

    ml_result = run_local_ml_model(diff)
    console.print(
        f"[dim]Local ML verdict: {ml_result['ml_risk']} "
        f"({ml_result['confidence']}% confidence, model v{ml_result['model_version']})[/dim]"
    )

    console.print("Running deep semantic LLM analysis...")
    ai_result = run_cloud_llm(diff, getattr(config, "api_key", "mock_key_for_now"), ml_result)

    user_decision = display_interactive_popup(ai_result, branch)
    save_local_telemetry(config, branch, ai_result, commit_hash, user_decision)

    if user_decision == "CANCELLED":
        raise typer.Exit(code=1)
    raise typer.Exit(code=0)