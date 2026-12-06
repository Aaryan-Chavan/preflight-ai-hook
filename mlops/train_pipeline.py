import datetime
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import joblib
import pandas as pd
import requests
from google import genai
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import (
    EntryNotFoundError,
    HfHubHTTPError,
    RepositoryNotFoundError,
)
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import FeatureUnion, Pipeline

# --- Configuration ---
HF_MODEL_REPO = os.getenv("HF_MODEL_REPO", "Aaryan-Chavan/preflight-security-ml")
HF_DATASET_REPO = os.getenv("HF_DATASET_REPO", "Aaryan-Chavan/preflight-security-dataset")
HF_TOKEN = os.getenv("HF_TOKEN", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "")
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "")

GEMINI_MODEL = "gemini-3.5-flash-lite"
NVIDIA_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"
NVIDIA_URL = "https://integrate.api.nvidia.com/v1/chat/completions"

RETENTION_DAYS = 365 * 3  # 3-year rolling window for temporal records
LOOKBACK_DAYS = 35        # 30-day schedule + 5-day overlap buffer
MIN_MACRO_F1 = 0.75       # 5-fold CV deployment quality gate
BATCH_SIZE = 8            # 8 advisories x 2 independent snippets = 16 rows per batch

# True = stop the entire pipeline immediately if ANY configured key/token hits a limit
STOP_ON_ANY_LIMIT = True

LIMIT_HTTP_CODES = {401, 402, 403, 429, 507}
LIMIT_KEYWORDS = (
    "429",
    "resource_exhausted",
    "quota",
    "rate limit",
    "too many requests",
    "egress",
    "payment required",
    "insufficient",
    "credit",
    "storage limit",
)

WORK_DIR = Path("mlops_artifacts")
WORK_DIR.mkdir(exist_ok=True)
METRICS_PATH = Path("mlops/pipeline_metrics.json")

# Pure scikit-learn vocabulary of high-signal risky & safe code tokens (joblib-safe)
SECURITY_SIGNAL_VOCAB = [
    "eval", "exec", "system", "popen", "shell", "pickle", "loads", "yaml",
    "unsafe", "verify", "false", "md5", "sha1", "innerhtml", "dangerouslysetinnerhtml",
    "password", "secret", "apikey", "api_key", "token", "aws_secret_access_key",
    "debug", "select", "insert", "delete", "drop", "execute", "query",
    "child_process", "subprocess", "chmod", "chown", "rm", "rf", "cors",
    "environ", "getenv", "bcrypt", "argon2", "textcontent", "prepared",
    "parameterized", "escape", "sanitize", "validate", "hmac", "secrets",
    "logging", "logger", "pytest", "unittest", "typing", "dataclass",
]

# Balanced evergreen baseline kept permanently so classic security patterns are retained
EVERGREEN_SEED = [
    ("seed-01", "python", "AWS_SECRET_ACCESS_KEY = 'wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY'", "RISKY"),
    ("seed-02", "python", "cursor.execute(f'SELECT * FROM users WHERE email = \"{user_email}\"')", "RISKY"),
    ("seed-03", "javascript", "const stripeKey = 'sk_" + "live_51H8xYzAbCdEfGhIjKlMnOpQrStUvWxYz';", "RISKY"),
    ("seed-04", "python", "os.system('rm -rf ' + user_supplied_path)", "RISKY"),
    ("seed-05", "javascript", "eval(req.body.expression);", "RISKY"),
    ("seed-06", "python", "db_password = 'ProdPassword2026!'", "RISKY"),
    ("seed-07", "javascript", "child_process.exec(`grep ${req.query.term} /var/log/app.log`)", "RISKY"),
    ("seed-08", "python", "pickle.loads(request.data)", "RISKY"),
    ("seed-09", "python", "requests.get(url, verify=False)", "RISKY"),
    ("seed-10", "javascript", "res.header('Access-Control-Allow-Origin', '*');", "RISKY"),
    ("seed-11", "python", "hashlib.md5(password.encode()).hexdigest()", "RISKY"),
    ("seed-12", "javascript", "document.getElementById('out').innerHTML = userBio;", "RISKY"),
    ("seed-13", "python", "app.run(host='0.0.0.0', debug=True)", "RISKY"),
    ("seed-14", "javascript", "const token = jwt.sign(payload, 'default_secret');", "RISKY"),
    ("seed-15", "python", "subprocess.Popen(cmd, shell=True)", "RISKY"),
    ("seed-16", "python", "yaml.load(raw_config, Loader=yaml.Loader)", "RISKY"),
    ("seed-17", "python", "api_key = os.environ.get('GEMINI_API_KEY')", "SAFE"),
    ("seed-18", "python", "cursor.execute('SELECT * FROM users WHERE id = %s', (user_id,))", "SAFE"),
    ("seed-19", "javascript", "const hash = await bcrypt.hash(password, 12);", "SAFE"),
    ("seed-20", "python", "def add_numbers(a: int, b: int) -> int: return a + b", "SAFE"),
    ("seed-21", "javascript", "element.textContent = userComment;", "SAFE"),
    ("seed-22", "python", "with open(safe_path, 'r', encoding='utf-8') as f: data = json.load(f)", "SAFE"),
    ("seed-23", "javascript", "try { await saveRecord(row); } catch (err) { logger.error(err); }", "SAFE"),
    ("seed-24", "python", "subprocess.run(['git', 'status'], check=True, capture_output=True)", "SAFE"),
    ("seed-25", "python", "config = yaml.safe_load(raw_text)", "SAFE"),
    ("seed-26", "python", "token = secrets.token_urlsafe(32)", "SAFE"),
    ("seed-27", "javascript", "const total = items.reduce((sum, item) => sum + item.price, 0);", "SAFE"),
    ("seed-28", "python", "return [row.strip().lower() for row in lines if row.strip()]", "SAFE"),
    ("seed-29", "javascript", "const url = new URL(inputUrl); if (url.protocol !== 'https:') throw new Error('Invalid');", "SAFE"),
    ("seed-30", "python", "hmac.compare_digest(computed_sig, provided_sig)", "SAFE"),
    ("seed-31", "javascript", "res.status(200).json({ status: 'ok', count: records.length });", "SAFE"),
    ("seed-32", "python", "logger.info('Processed %d records in %.2fs', count, elapsed)", "SAFE"),
]


class QuotaOrAuthLimitError(RuntimeError):
    """Raised when any API key or token hits a free-tier limit, rate limit, or auth failure."""


def utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def normalize_label(raw_label: str) -> str:
    """Maps legacy 3-class labels and binary labels onto RISKY / SAFE."""
    val = str(raw_label or "").strip().upper()
    if val in {"RISKY", "HIGH", "MEDIUM", "CRITICAL"}:
        return "RISKY"
    if val in {"SAFE", "LOW"}:
        return "SAFE"
    return ""


def is_limit_or_auth_error(exc: Exception) -> bool:
    """Inspects HTTP status codes and error text for quota, billing, rate-limit, or auth errors."""
    status = getattr(exc, "code", None)
    if status is None:
        resp = getattr(exc, "response", None)
        status = getattr(resp, "status_code", None)
    if isinstance(status, int) and status in LIMIT_HTTP_CODES:
        return True
    msg = str(exc).lower()
    return any(keyword in msg for keyword in LIMIT_KEYWORDS)


def verify_hf_token(api: HfApi) -> None:
    """Fails immediately if HF_TOKEN is invalid, revoked, or rate-limited."""
    try:
        info = api.whoami()
        print(f"Authenticated Hugging Face account: {info.get('name', 'unknown')}")
    except Exception as exc:
        raise QuotaOrAuthLimitError(f"HF_TOKEN verification failed: {exc}") from exc


def fetch_recent_ghsa_advisories(days: int = LOOKBACK_DAYS, max_items: int = 40) -> list[dict]:
    """Fetches GitHub-reviewed global security advisories; halts on GitHub rate/auth limits."""
    since_date = (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=days)).strftime("%Y-%m-%d")
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if GITHUB_TOKEN:
        headers["Authorization"] = f"Bearer {GITHUB_TOKEN}"

    params = {
        "type": "reviewed",
        "published": f">={since_date}",
        "per_page": min(max_items, 100),
    }
    resp = requests.get("https://api.github.com/advisories", headers=headers, params=params, timeout=20)
    if resp.status_code in LIMIT_HTTP_CODES or resp.headers.get("X-RateLimit-Remaining") == "0":
        raise QuotaOrAuthLimitError(
            f"GITHUB_TOKEN / GitHub API limit reached (HTTP {resp.status_code}): {resp.text[:250]}"
        )
    resp.raise_for_status()

    advisories = resp.json()
    cleaned = []
    for adv in advisories[:max_items]:
        cleaned.append({
            "id": adv.get("ghsa_id", ""),
            "severity": (adv.get("severity") or "medium").upper(),
            "summary": (adv.get("summary") or "")[:300],
            "description": (adv.get("description") or "")[:600],
            "cwes": [c.get("cwe_id") for c in adv.get("cwes", []) if c.get("cwe_id")],
        })
    print(f"Fetched {len(cleaned)} GHSA advisories since {since_date}.")
    return cleaned


def build_judge_prompt(batch: list[dict]) -> str:
    return f"""
You are a security dataset engineer for a pre-commit code scanner.
For EACH security advisory below, generate TWO INDEPENDENT objects:
1. A vulnerable code snippet (1-4 lines) illustrating the security bug pattern from the advisory.
   - "record_id": "<advisory_id>-risky"
   - "label": "RISKY"
2. A COMPLETELY UNRELATED, ordinary clean/safe code snippet (1-4 lines) in the same language
   (e.g., data formatting, math helper, logging, parameterized query, env lookup, unit test)
   using DIFFERENT variable names and logic so it does NOT resemble the vulnerable snippet.
   - "record_id": "<advisory_id>-clean"
   - "label": "SAFE"

Rules:
- Return ONLY a valid JSON array (no markdown fences, no commentary).
- Do NOT put comments like "vulnerable" or "safe" inside code_sample.
- Each object MUST have these exact keys:
  - "record_id": string
  - "language": lowercase language ("python", "javascript", "typescript", "go", "java", or "unknown")
  - "code_sample": realistic 1-4 line code snippet
  - "label": "RISKY" or "SAFE"
  - "retention_type": "evergreen" if timeless (secrets, SQLi, RCE, path traversal, XSS, clean utility) or "temporal" if tied to a specific framework/package version

Advisories:
{json.dumps(batch, indent=2)}
""".strip()


def parse_json_array(raw_text: str) -> list[dict]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
    if cleaned.endswith("```"):
        cleaned = cleaned.rsplit("```", 1)[0]
    cleaned = cleaned.strip()
    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start != -1 and end != -1:
        cleaned = cleaned[start : end + 1]
    data = json.loads(cleaned)
    return data if isinstance(data, list) else []


def call_gemini(prompt: str) -> list[dict]:
    client = genai.Client(api_key=GEMINI_API_KEY)
    response = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
    return parse_json_array(response.text or "")


def call_nvidia_fallback(prompt: str) -> list[dict]:
    headers = {
        "Authorization": f"Bearer {NVIDIA_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": NVIDIA_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
        "max_tokens": 4096,
        "stream": False,
    }
    resp = requests.post(NVIDIA_URL, headers=headers, json=payload, timeout=45)
    if resp.status_code in LIMIT_HTTP_CODES:
        raise QuotaOrAuthLimitError(
            f"NVIDIA_API_KEY limit/auth error (HTTP {resp.status_code}): {resp.text[:250]}"
        )
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"]
    return parse_json_array(content)


def synthesize_labeled_rows(advisories: list[dict]) -> pd.DataFrame:
    """Converts advisories into independent RISKY and SAFE snippets; halts immediately on quota/auth limits."""
    if not GEMINI_API_KEY and not NVIDIA_API_KEY:
        raise QuotaOrAuthLimitError("Neither GEMINI_API_KEY nor NVIDIA_API_KEY is configured.")

    rows = []
    now = utc_now_iso()

    for i in range(0, len(advisories), BATCH_SIZE):
        batch = advisories[i : i + BATCH_SIZE]
        prompt = build_judge_prompt(batch)
        parsed = []

        if GEMINI_API_KEY:
            try:
                parsed = call_gemini(prompt)
            except Exception as exc:
                if is_limit_or_auth_error(exc) and STOP_ON_ANY_LIMIT:
                    raise QuotaOrAuthLimitError(
                        f"GEMINI_API_KEY hit free-tier or auth limit on batch {i // BATCH_SIZE + 1}: {exc}"
                    ) from exc
                print(f"Gemini batch {i // BATCH_SIZE + 1} returned a non-limit error ({exc}); trying NVIDIA fallback...")

        if not parsed and NVIDIA_API_KEY:
            try:
                parsed = call_nvidia_fallback(prompt)
            except QuotaOrAuthLimitError:
                raise
            except Exception as exc:
                if is_limit_or_auth_error(exc):
                    raise QuotaOrAuthLimitError(
                        f"NVIDIA_API_KEY hit free-tier or auth limit on batch {i // BATCH_SIZE + 1}: {exc}"
                    ) from exc
                print(f"NVIDIA fallback batch {i // BATCH_SIZE + 1} failed ({exc}); skipping batch.")

        for item in parsed:
            label = normalize_label(item.get("label", ""))
            code = str(item.get("code_sample", "")).strip()
            if label not in {"RISKY", "SAFE"} or len(code) < 8:
                continue
            retention = item.get("retention_type", "temporal")
            if retention not in {"evergreen", "temporal"}:
                retention = "temporal"
            rows.append({
                "record_id": str(item.get("record_id") or hashlib.sha1(code.encode()).hexdigest()[:12]),
                "language": str(item.get("language", "unknown")).lower(),
                "code_sample": code,
                "label": label,
                "retention_type": retention,
                "ingested_at": now,
            })

        # Respect free-tier RPM limits
        if i + BATCH_SIZE < len(advisories):
            time.sleep(15)

    return pd.DataFrame(rows)


def build_seed_df() -> pd.DataFrame:
    now = utc_now_iso()
    return pd.DataFrame([
        {
            "record_id": rid,
            "language": lang,
            "code_sample": code,
            "label": label,
            "retention_type": "evergreen",
            "ingested_at": now,
        }
        for rid, lang, code, label in EVERGREEN_SEED
    ])


def load_existing_dataset() -> pd.DataFrame:
    """Loads Parquet dataset from HF; initializes seed ONLY if repo/file does not exist yet."""
    try:
        local_parquet = hf_hub_download(
            repo_id=HF_DATASET_REPO,
            filename="preflight_dataset.parquet",
            repo_type="dataset",
            token=HF_TOKEN,
        )
        df = pd.read_parquet(local_parquet)
        # Drop legacy near-duplicate paired rows from earlier experiment if present
        df = df[~df["record_id"].astype(str).str.endswith("-safe")].copy()
        df["label"] = df["label"].map(normalize_label)
        df = df[df["label"].isin({"RISKY", "SAFE"})].copy()
        print(f"Loaded existing dataset from Hugging Face: {len(df)} clean rows.")
        return df
    except (RepositoryNotFoundError, EntryNotFoundError):
        print("No existing HF dataset found (first run). Initializing with evergreen seed.")
        return build_seed_df()
    except HfHubHTTPError as exc:
        raise QuotaOrAuthLimitError(f"HF_TOKEN / Hub error while loading dataset: {exc}") from exc


def prune_expired_rows(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Removes temporal records older than 3 years while preserving evergreen fundamentals."""
    cutoff = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=RETENTION_DAYS)
    timestamps = pd.to_datetime(df["ingested_at"], utc=True, errors="coerce")
    keep_mask = (df["retention_type"] == "evergreen") | (timestamps >= cutoff)
    pruned = df[keep_mask].copy()
    removed = len(df) - len(pruned)
    return pruned, removed


def build_classifier() -> Pipeline:
    """Pure scikit-learn FeatureUnion (word TF-IDF + char TF-IDF + security signal vocab)."""
    features = FeatureUnion([
        (
            "word",
            TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=6000,
                sublinear_tf=True,
                token_pattern=r"(?u)\b\w+\b|[(){}\[\]=+\-*/.$<>'\"]+",
            ),
        ),
        (
            "char",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                max_features=12000,
                sublinear_tf=True,
            ),
        ),
        (
            "signals",
            CountVectorizer(
                vocabulary=SECURITY_SIGNAL_VOCAB,
                binary=True,
                lowercase=True,
            ),
        ),
    ])
    return Pipeline([
        ("features", features),
        ("clf", LogisticRegression(max_iter=1500, class_weight="balanced", C=2.0)),
    ])


def train_and_evaluate(df: pd.DataFrame) -> tuple[Pipeline, dict]:
    df["feature_text"] = df["language"].fillna("unknown") + " " + df["code_sample"].fillna("")
    X = df["feature_text"]
    y = df["label"]

    min_class_count = int(y.value_counts().min())
    n_splits = max(2, min(5, min_class_count))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    cv_preds = cross_val_predict(build_classifier(), X, y, cv=cv)
    macro_f1 = float(f1_score(y, cv_preds, average="macro"))
    report = classification_report(y, cv_preds, output_dict=True, zero_division=0)

    # Fit final model on full dataset (only deployed if CV macro_f1 passes gate)
    final_model = build_classifier()
    final_model.fit(X, y)

    metrics = {
        "eval_method": f"{n_splits}-fold stratified CV",
        "target_type": "binary (RISKY vs SAFE)",
        "macro_f1": round(macro_f1, 4),
        "total_samples": int(len(df)),
        "class_distribution": y.value_counts().to_dict(),
        "per_class_f1": {k: round(v["f1-score"], 4) for k, v in report.items() if k in {"RISKY", "SAFE"}},
    }
    return final_model, metrics


def next_version() -> str:
    """Increments patch version; defaults to 1.0.0 ONLY if version.txt does not exist yet."""
    try:
        v_path = hf_hub_download(
            repo_id=HF_MODEL_REPO,
            filename="version.txt",
            repo_type="model",
            token=HF_TOKEN,
        )
        major, minor, patch = [int(x) for x in Path(v_path).read_text().strip().split(".")]
        return f"{major}.{minor}.{patch + 1}"
    except (RepositoryNotFoundError, EntryNotFoundError):
        return "1.0.0"
    except HfHubHTTPError as exc:
        raise QuotaOrAuthLimitError(f"HF_TOKEN / Hub error while reading version.txt: {exc}") from exc


def sync_dataset_to_huggingface(api: HfApi, df: pd.DataFrame) -> None:
    """Persists the pruned dataset even if a model fails the F1 gate, so labeled data accumulates."""
    try:
        api.create_repo(repo_id=HF_DATASET_REPO, repo_type="dataset", exist_ok=True)
        dataset_file = WORK_DIR / "preflight_dataset.parquet"
        df.drop(columns=["feature_text"], errors="ignore").to_parquet(dataset_file, index=False)
        api.upload_file(
            path_or_fileobj=str(dataset_file),
            path_in_repo="preflight_dataset.parquet",
            repo_id=HF_DATASET_REPO,
            repo_type="dataset",
            commit_message=f"Monthly dataset sync ({len(df)} rows)",
        )
    except HfHubHTTPError as exc:
        raise QuotaOrAuthLimitError(f"HF_TOKEN / Hub limit reached during dataset sync: {exc}") from exc

    try:
        api.super_squash_history(
            repo_id=HF_DATASET_REPO,
            repo_type="dataset",
            commit_message="Squash dataset history after retention cleanup",
        )
    except Exception as exc:
        print(f"Note: Dataset history squash skipped ({exc}).")


def deploy_model_to_huggingface(api: HfApi, model: Pipeline, metrics: dict) -> str:
    try:
        api.create_repo(repo_id=HF_MODEL_REPO, repo_type="model", exist_ok=True)

        new_ver = next_version()
        model_file = WORK_DIR / "security_model.pkl"
        version_file = WORK_DIR / "version.txt"
        metrics_file = WORK_DIR / "training_metrics.json"

        joblib.dump(model, model_file, compress=3)
        version_file.write_text(new_ver + "\n", encoding="utf-8")
        metrics_file.write_text(json.dumps({**metrics, "version": new_ver, "updated_at": utc_now_iso()}, indent=2))

        # Upload model & metrics first, then version.txt last so clients avoid partial releases
        api.upload_file(
            path_or_fileobj=str(model_file),
            path_in_repo="security_model.pkl",
            repo_id=HF_MODEL_REPO,
            repo_type="model",
            commit_message=f"Deploy security_model.pkl v{new_ver}",
        )
        api.upload_file(
            path_or_fileobj=str(metrics_file),
            path_in_repo="training_metrics.json",
            repo_id=HF_MODEL_REPO,
            repo_type="model",
            commit_message=f"Upload training metrics v{new_ver}",
        )
        api.upload_file(
            path_or_fileobj=str(version_file),
            path_in_repo="version.txt",
            repo_id=HF_MODEL_REPO,
            repo_type="model",
            commit_message=f"Bump version to {new_ver}",
        )
    except HfHubHTTPError as exc:
        raise QuotaOrAuthLimitError(f"HF_TOKEN / Hub limit reached during model deploy: {exc}") from exc

    try:
        api.super_squash_history(
            repo_id=HF_MODEL_REPO,
            repo_type="model",
            commit_message=f"Squash model history at v{new_ver}",
        )
    except Exception as exc:
        print(f"Note: Model history squash skipped ({exc}).")

    return new_ver


def main():
    if not HF_TOKEN:
        raise QuotaOrAuthLimitError("HF_TOKEN environment variable is missing.")

    api = HfApi(token=HF_TOKEN)
    verify_hf_token(api)

    existing_df = load_existing_dataset()
    seed_df = build_seed_df()
    advisories = fetch_recent_ghsa_advisories()
    new_df = synthesize_labeled_rows(advisories) if advisories else pd.DataFrame()

    if advisories and new_df.empty:
        raise QuotaOrAuthLimitError("Advisories were fetched but 0 rows were labeled; halting to prevent stale deployment.")

    frames = [seed_df, existing_df]
    if not new_df.empty:
        frames.append(new_df)
    combined = pd.concat(frames, ignore_index=True)
    combined = combined.drop_duplicates(subset=["record_id"], keep="last")
    cleaned_df, expired_removed = prune_expired_rows(combined)

    print(f"Dataset summary: {len(cleaned_df)} total rows ({len(new_df)} added, {expired_removed} expired & removed).")

    sync_dataset_to_huggingface(api, cleaned_df)

    model, metrics = train_and_evaluate(cleaned_df)
    print("Evaluation metrics:", json.dumps(metrics, indent=2))

    deployed_version = None
    gate_passed = metrics["macro_f1"] >= MIN_MACRO_F1

    if gate_passed:
        deployed_version = deploy_model_to_huggingface(api, model, metrics)
        print(f"Evaluation gate passed. Deployed v{deployed_version} to Hugging Face.")
    else:
        print(f"Evaluation gate FAILED (macro_f1={metrics['macro_f1']} < {MIN_MACRO_F1}). Skipping model deployment.")

    # Heartbeat file committed back to GitHub to keep the 30-day cron active
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    heartbeat = {
        "last_run_utc": utc_now_iso(),
        "status": "deployed" if gate_passed else "gate_failed",
        "new_rows_added": int(len(new_df)),
        "expired_rows_removed": int(expired_removed),
        "gate_passed": gate_passed,
        "deployed_version": deployed_version,
        "metrics": metrics,
    }
    METRICS_PATH.write_text(json.dumps(heartbeat, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except QuotaOrAuthLimitError as err:
        print(f"[HALT] API key or token limit reached — stopping training and weight shipping:\n{err}", file=sys.stderr)
        sys.exit(2)