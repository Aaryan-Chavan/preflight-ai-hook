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
import ollama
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

# --- Optional Environment Overrides ---
ENV_OLLAMA_MODEL = os.getenv("PREFLIGHT_OLLAMA_MODEL", "").strip()
ENV_GEMINI_MODEL = os.getenv("PREFLIGHT_GEMINI_MODEL", "").strip()
ENV_GROK_MODEL = os.getenv("PREFLIGHT_GROK_MODEL", "").strip()
GROK_API_URL = "https://api.x.ai/v1/chat/completions"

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
    Extracts (language, added_code_chunk) pairs from a unified git diff while
    skipping comments and pure import statements to avoid false positives.
    """
    if not diff_text.strip():
        return []

    hunks: list[tuple[str, str]] = []
    current_lang = "unknown"
    current_lines: list[str] = []

    def is_ignorable(code_line: str) -> bool:
        return (
            not code_line
            or code_line.startswith("#")
            or code_line.startswith("//")
            or code_line.startswith("import ")
            or code_line.startswith("from ")
        )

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
        cleaned = [ln.strip() for ln in diff_text.splitlines() if not is_ignorable(ln.strip())]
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
            if is_ignorable(added):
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
        pass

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
        elif max_risky_prob >= 0.55:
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

    console.print("[dim]Executing offline ML heuristics...[/dim]")
    lowered = diff_text.lower()
    if any(tok in lowered for tok in ("password", "secret", "eval(", "os.system(", "shell=true")):
        return {"ml_risk": "HIGH", "confidence": 90, "model_version": "heuristic-fallback", "risky_probability": 0.9}
    return {"ml_risk": "LOW", "confidence": 92, "model_version": "heuristic-fallback", "risky_probability": 0.08}


def build_review_prompt(diff_text: str, ml_baseline: dict) -> str:
    ml_risk = ml_baseline.get("ml_risk", "LOW")
    ml_conf = ml_baseline.get("confidence", 90)
    ml_ver = ml_baseline.get("model_version", "unknown")
    flagged = ml_baseline.get("flagged_snippet", "")

    return f"""
You are Preflight AI, an autonomous pre-push code review and security agent.
Review the git diff below and return ONLY a strict JSON object with no markdown formatting or extra text.

Local ML screener (v{ml_ver}) scored this diff as {ml_risk} risk ({ml_conf}% confidence).
Top ML-flagged hunk (verify whether it is a real vulnerability or a false positive): {flagged or "None"}

Your review MUST:
1. Summarize the actual code changes in this push (files/functions modified and what they do).
2. Check for real security and reliability issues (hardcoded secrets, SQL/command injection, unsafe eval/deserialization, XSS, unhandled exceptions, broken logic).
3. Override the local ML score if the flagged hunk is actually safe boilerplate.

Return strict JSON matching this schema:
{{
    "risk_level": "LOW" | "MEDIUM" | "HIGH",
    "confidence_percentage": 0-100,
    "ai_recommendation": "A concise 1-2 sentence verdict on whether this push is safe and why.",
    "ai_summary": "A clear 3-5 sentence summary of what the pushed code changes do, any real security/bug findings, and suggested fixes (if any)."
}}

Git Diff:
{diff_text[:10000]}
""".strip()


def parse_llm_json(raw_text: str, ml_baseline: dict) -> AIResult:
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text or "", flags=re.DOTALL).strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
    if cleaned.endswith("```"):
        cleaned = cleaned.rsplit("```", 1)[0]
    cleaned = cleaned.strip()

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1:
        cleaned = cleaned[start : end + 1]

    data = json.loads(cleaned)
    risk = str(data.get("risk_level", ml_baseline.get("ml_risk", "LOW"))).upper()
    if risk not in {"LOW", "MEDIUM", "HIGH"}:
        risk = ml_baseline.get("ml_risk", "LOW")

    try:
        conf = int(round(float(data.get("confidence_percentage", ml_baseline.get("confidence", 85)))))
    except Exception:
        conf = int(ml_baseline.get("confidence", 85))

    return AIResult(
        risk_level=risk,
        confidence_percentage=max(0, min(100, conf)),
        ai_recommendation=str(data.get("ai_recommendation", "Code review completed.")).strip(),
        ai_summary=str(data.get("ai_summary", "Code changes analyzed.")).strip(),
    )


def verify_selected_ollama_model(selected_model: str) -> str:
    """Strictly verifies the user's chosen Ollama model without auto-selecting a different one."""
    if not selected_model:
        raise RuntimeError("No Ollama model selected. Run `preflight init --reconfigure` to choose your model.")

    listed = ollama.list()
    raw_models = listed.get("models", []) if isinstance(listed, dict) else getattr(listed, "models", [])
    names = []
    for m in raw_models:
        name = (m.get("model") or m.get("name")) if isinstance(m, dict) else getattr(m, "model", None)
        if name:
            names.append(name)

    if selected_model in names:
        return selected_model
    if f"{selected_model}:latest" in names:
        return f"{selected_model}:latest"

    raise RuntimeError(
        f"Configured Ollama model '{selected_model}' is not installed. "
        f"Run `ollama pull {selected_model}` or `preflight init --reconfigure` to pick another model."
    )


def call_local_ollama(prompt: str, selected_model: str, ml_baseline: dict) -> AIResult:
    model_name = verify_selected_ollama_model(selected_model)
    console.print(f"[dim]Running Local LLM review via Ollama ({model_name})...[/dim]")
    response = ollama.chat(
        model=model_name,
        messages=[{"role": "user", "content": prompt}],
        format="json",
        options={"temperature": 0.1},
    )
    content = response["message"]["content"] if isinstance(response, dict) else response.message.content
    return parse_llm_json(content, ml_baseline)


def call_gemini_llm(prompt: str, api_key: str, model_name: str, ml_baseline: dict) -> AIResult:
    console.print(f"[dim]Running cloud LLM review via Gemini ({model_name})...[/dim]")
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
    )
    return parse_llm_json(response.text or "", ml_baseline)


def call_grok_llm(prompt: str, api_key: str, model_name: str, ml_baseline: dict) -> AIResult:
    console.print(f"[dim]Running cloud LLM review via Grok ({model_name})...[/dim]")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": "You are Preflight AI, a strict JSON pre-push security reviewer."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.1,
    }
    resp = requests.post(GROK_API_URL, headers=headers, json=payload, timeout=45)
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"]
    return parse_llm_json(content, ml_baseline)


def ml_fallback_result(ml_baseline: dict, reason: str) -> AIResult:
    ml_risk = ml_baseline.get("ml_risk", "LOW")
    ml_conf = ml_baseline.get("confidence", 90)
    ml_ver = ml_baseline.get("model_version", "unknown")
    flagged = ml_baseline.get("flagged_snippet", "")
    return AIResult(
        risk_level=ml_risk,
        confidence_percentage=ml_conf,
        ai_recommendation=f"{reason} Score based on local ML model (v{ml_ver}).",
        ai_summary=(
            f"{reason} Assessment fell back to local ML model v{ml_ver} "
            f"({ml_risk} risk at {ml_conf}% confidence). Top analyzed snippet: {flagged or 'N/A'}"
        ),
    )


def run_llm_analysis(diff_text: str, config, ml_baseline: dict) -> AIResult:
    if not diff_text:
        return AIResult(
            risk_level="LOW",
            confidence_percentage=100,
            ai_recommendation="No code changes detected.",
            ai_summary="The push contains no modified files or diff content to analyze.",
        )

    provider = getattr(config, "llm_provider", "Local LLM (Ollama)") or "Local LLM (Ollama)"
    saved_key = getattr(config, "api_key", "") or ""
    if saved_key == "mock_key_for_now":
        saved_key = ""

    saved_model = (getattr(config, "llm_model", "") or "").strip()
    prompt = build_review_prompt(diff_text, ml_baseline)

    try:
        if provider == "Local LLM (Ollama)":
            selected_model = ENV_OLLAMA_MODEL or saved_model or (getattr(config, "local_model", "") or "").strip()
            if not selected_model:
                return ml_fallback_result(ml_baseline, "No local Ollama model selected (run `preflight init --reconfigure`).")
            return call_local_ollama(prompt, selected_model, ml_baseline)

        if provider == "Gemini":
            api_key = saved_key or os.getenv("GEMINI_API_KEY", "")
            if not api_key:
                return ml_fallback_result(ml_baseline, "No Gemini API key configured (run `preflight init --reconfigure`).")
            selected_model = ENV_GEMINI_MODEL or saved_model
            if not selected_model:
                return ml_fallback_result(ml_baseline, "No Gemini model selected (run `preflight init --reconfigure`).")
            return call_gemini_llm(prompt, api_key, selected_model, ml_baseline)

        if provider == "Grok":
            api_key = saved_key or os.getenv("XAI_API_KEY", "")
            if not api_key:
                return ml_fallback_result(ml_baseline, "No Grok API key configured (run `preflight init --reconfigure`).")
            selected_model = ENV_GROK_MODEL or saved_model
            if not selected_model:
                return ml_fallback_result(ml_baseline, "No Grok model selected (run `preflight init --reconfigure`).")
            return call_grok_llm(prompt, api_key, selected_model, ml_baseline)

        return ml_fallback_result(ml_baseline, f"Unsupported provider '{provider}'.")
    except Exception as exc:
        console.print(f"[yellow]{provider} analysis failed: {exc}. Falling back to local ML model.[/yellow]")
        return ml_fallback_result(ml_baseline, f"{provider} unreachable ({exc}).")


def _to_firestore_value(value) -> dict:
    """Converts a Python value into Firestore REST API typed field format."""
    if value is None:
        return {"nullValue": None}
    if isinstance(value, bool):
        return {"booleanValue": value}
    if isinstance(value, int):
        return {"integerValue": str(value)}
    if isinstance(value, float):
        return {"doubleValue": value}
    if isinstance(value, str):
        return {"stringValue": value}
    if isinstance(value, list):
        return {"arrayValue": {"values": [_to_firestore_value(v) for v in value]}}
    if isinstance(value, dict):
        return {"mapValue": {"fields": {str(k): _to_firestore_value(v) for k, v in value.items()}}}
    return {"stringValue": str(value)}


def _push_log_to_firestore(payload: dict) -> tuple[bool, str, bool]:
    """
    Writes a single telemetry log directly to Firestore via REST using ~/.preflight/firebase.json.
    Returns (success, detail, abort_batch).
    """
    fb_config_path = Path.home() / ".preflight" / "firebase.json"
    if not fb_config_path.exists():
        return False, "firebase.json not configured", True

    try:
        fb_config = json.loads(fb_config_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"invalid firebase.json ({exc})", True

    project_id = (fb_config.get("projectId") or "").strip()
    api_key = (fb_config.get("apiKey") or "").strip()
    if not project_id or not api_key:
        return False, "missing projectId or apiKey in firebase.json", True

    safe_hash = re.sub(r"[^a-zA-Z0-9_-]", "", str(payload.get("report_id", "push"))) or "push"
    safe_ts = re.sub(r"[^0-9]", "", str(payload.get("timestamp", "")))[:14]
    doc_id = f"{safe_hash}_{safe_ts}" if safe_ts else safe_hash

    url = f"[https://firestore.googleapis.com/v1/projects/](https://firestore.googleapis.com/v1/projects/){project_id}/databases/(default)/documents/reports/{doc_id}"
    body = {"fields": {str(k): _to_firestore_value(v) for k, v in payload.items()}}

    try:
        resp = requests.patch(url, params={"key": api_key}, json=body, timeout=5.0)
        if resp.ok:
            return True, doc_id, False
        return False, f"HTTP {resp.status_code}: {resp.text[:160]}", False
    except requests.RequestException as exc:
        return False, str(exc), True


def save_local_telemetry(config, branch: str, ai_result: AIResult, commit_hash: str, user_decision: str):
    """Syncs commit telemetry directly to Firestore immediately, with local offline buffering on failure."""
    preflight_dir = Path.home() / ".preflight"
    preflight_dir.mkdir(exist_ok=True)
    logs_path = preflight_dir / "logs.json"

    payload = {
        "report_id": commit_hash,
        "user_id": getattr(config, "user_id", "local-user"),
        "device_id": getattr(config, "device_id", "local-device"),
        "os_type": getattr(config, "os_type", ""),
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

    pending_logs = []
    if logs_path.exists():
        try:
            loaded = json.loads(logs_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                pending_logs = [entry for entry in loaded if isinstance(entry, dict)]
        except Exception:
            pending_logs = []

    remaining_logs = []
    synced_current = False
    last_error = ""
    abort_batch = False

    # Flush any older offline logs first, then sync the current push immediately
    for entry in [*reversed(pending_logs), payload]:
        if abort_batch:
            remaining_logs.insert(0, entry)
            continue
        ok, info, should_abort = _push_log_to_firestore(entry)
        if ok:
            if entry is payload:
                synced_current = True
        else:
            last_error = info
            remaining_logs.insert(0, entry)
            if should_abort:
                abort_batch = True

    if remaining_logs:
        logs_path.write_text(json.dumps(remaining_logs[:50], indent=4), encoding="utf-8")
    elif logs_path.exists():
        logs_path.unlink()

    if synced_current:
        console.print(f"[green]Telemetry synced live to Firestore (Decision: {user_decision}).[/green]")
    else:
        console.print(f"[yellow]Firestore sync failed ({last_error}). Buffered locally for retry.[/yellow]")


def display_interactive_popup(ai_result: AIResult, branch: str = "main") -> str:
    """Launches a native graphical window with clickable buttons and an expandable AI summary."""
    decision_container = {"result": "CANCELLED"}

    root = tk.Tk()
    root.title("Preflight AI Code Review")
    root.geometry("500x410")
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
    summary_text = tk.Text(text_box_frame, height=6, wrap="word", bg="#0d0e13", fg="#e3e1e9", font=("JetBrains Mono", 9), bd=0, relief="flat")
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

    active_model = config.llm_model or config.local_model or "unset"
    console.print(f"Running deep semantic LLM analysis ({config.llm_provider} — {active_model})...")
    ai_result = run_llm_analysis(diff, config, ml_result)

    user_decision = display_interactive_popup(ai_result, branch)
    save_local_telemetry(config, branch, ai_result, commit_hash, user_decision)

    if user_decision == "CANCELLED":
        raise typer.Exit(code=1)
    raise typer.Exit(code=0)
