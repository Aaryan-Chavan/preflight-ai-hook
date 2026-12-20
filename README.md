<div align="center">
  <img src="https://preflight-ai-setup-guide.netlify.app/preflight_logo_hd.png" alt="Preflight AI Logo" width="88" />
  <h1>Preflight AI</h1>
  <p><strong>Autonomous Git <code>pre-push</code> security gates, dual-layer AI code review, and private device telemetry.</strong></p>

  <p>
    <a href="https://pypi.org/project/preflight-ai-hook/"><img src="https://img.shields.io/pypi/v/preflight-ai-hook?style=flat-square&label=PyPI&color=eab308&labelColor=181b22" alt="PyPI Version" /></a>
    <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-38bdf8?style=flat-square&logo=python&logoColor=white&labelColor=181b22" alt="Python 3.10+" /></a>
    <a href="https://preflight-ai-setup-guide.netlify.app"><img src="https://img.shields.io/badge/Setup_Guide-Live_Docs-eab308?style=flat-square&logo=netlify&logoColor=white&labelColor=181b22" alt="Interactive Setup Guide" /></a>
    <a href="https://github.com/Aaryan-Chavan/preflight-ai-hook"><img src="https://img.shields.io/badge/Local--First-Ollama%20%7C%20Gemini%20%7C%20Grok-10b981?style=flat-square&labelColor=181b22" alt="Supported AI Backends" /></a>
    <a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/License-MIT-a1a8b5?style=flat-square&labelColor=181b22" alt="MIT License" /></a>
  </p>

  <p>
    <a href="#real-world-use--impact">Impact</a> •
    <a href="#project-flow">Project Flow</a> •
    <a href="#key-features">Features</a> •
    <a href="#supported-technologies">Supported Tech</a> •
    <a href="#quick-start">Quick Start</a> •
    <a href="#firebase--firestore-rules">Firestore Rules</a> •
    <a href="#screenshots">Screenshots</a> •
    <a href="#author">Author</a>
  </p>
</div>

---

## Overview

**Preflight AI** embeds an intelligent, local-first security checkpoint directly inside your Git workflow. Every time you run `git push`, Preflight intercepts the outgoing diff before it ever reaches a remote repository, screens added code hunks through a fast offline machine-learning classifier, runs deep semantic review with your chosen LLM (**Ollama**, **Google Gemini**, or **xAI Grok**), and puts a clean **Continue / Cancel** gate right in front of you.

Every push decision is logged privately to your own **Firebase Firestore** project and visualized in a local interactive **Telemetry Dashboard**—with zero SaaS lock-in, zero third-party code retention, and full offline resilience.

---

## Real-World Use & Impact

Modern development moves fast, and a single rushed `git push` can expose credentials, introduce injection flaws, or ship unsafe production changes before CI/CD or code review ever runs.

| Real-World Problem | How Preflight AI Solves It | Practical Impact |
| :--- | :--- | :--- |
| **Leaked secrets & keys in Git history** | Inspects outgoing diff hunks locally *before* commits leave your machine. | Prevents secret leaks before they touch public or shared remotes where git history is hard to scrub. |
| **Vulnerabilities caught too late in CI** | Runs dual-layer ML + semantic LLM checks inside `.git/hooks/pre-push`. | Shifts security left to the developer's workstation, cutting broken builds and rework cycles. |
| **Cloud security scanners & privacy limits** | Supports 100% offline **Ollama** models + local ML weights cached on disk. | Works on proprietary codebases with zero API costs and zero source code sent to external vendors. |
| **No visibility across repos & devices** | Syncs structured audit telemetry to your own private Firestore project. | Gives solo developers and teams a real-time pass/block audit trail across every laptop and workstation. |
| **Stale static security rules** | Automated monthly MLOps retraining pipeline syncs refreshed model artifacts via Hugging Face. | Keeps local screening aligned with evolving real-world vulnerability patterns (GHSA). |

---

## Project Flow

```text
  Developer runs `git push`
             │
             ▼
  ┌───────────────────────────────────────────────┐
  │  1. Git Pre-Push Hook (.git/hooks/pre-push)   │
  │     Extracts added diff hunks & filters noise │
  └──────────────────────┬────────────────────────┘
                         │
                         ▼
  ┌───────────────────────────────────────────────┐
  │  2. Layer 1 — Offline ML Risk Screener        │
  │     Local TF-IDF + classifier (auto-synced    │
  │     with Hugging Face monthly MLOps weights)  │
  └──────────────────────┬────────────────────────┘
                         │
                         ▼
  ┌───────────────────────────────────────────────┐
  │  3. Layer 2 — Deep Semantic LLM Review        │
  │     Local Ollama  │  Google Gemini  │  Grok   │
  └──────────────────────┬────────────────────────┘
                         │
                         ▼
  ┌───────────────────────────────────────────────┐
  │  4. Interactive Security Gate Popup           │
  │     Displays risk verdict, findings & reason  │
  │     Developer decides: [Continue] or [Cancel] │
  └──────────┬───────────────────────┬────────────┘
             │ Continue              │ Cancel
             ▼                       ▼
     Push proceeds to        Push aborted safely
     remote repository       (zero remote exposure)
             │                       │
             └───────────┬───────────┘
                         ▼
  ┌───────────────────────────────────────────────┐
  │  5. Private Telemetry & Live Dashboard        │
  │     Logs to user's Firestore (or buffers      │
  │     locally offline) → `preflight dashboard`  │
  └───────────────────────────────────────────────┘
```

### Stage-by-Stage Execution

1. **Hook Interception:** `.git/hooks/pre-push` invokes `preflight run-hook` automatically on every push.
2. **Smart Diff Extraction:** Parses only newly added code hunks ahead of the remote branch, ignoring boilerplate and noise.
3. **Offline ML Triage:** Scores risk locally in milliseconds using cached ML weights; automatically checks for validated updates from the monthly GHSA retraining pipeline.
4. **Dual-Layer LLM Verification:** Sends the diff context to your selected local (**Ollama**) or cloud (**Gemini** / **Grok**) model for deep semantic security inspection.
5. **Human-in-the-Loop Gate:** Presents the combined ML + LLM verdict clearly so you stay in full control—proceeding with the push or aborting immediately to fix the issue.
6. **Private Telemetry Sync:** Records structured push metadata (`reports` and `devices`) straight into your own Firestore database, falling back to an offline local queue (`~/.preflight/logs.json`) if disconnected and flushing automatically when you open `preflight dashboard`.

---

## Key Features

### Dual-Layer Autonomous Security
- **Git `pre-push` Gatekeeper:** Injects cleanly into any local repository via a single `preflight init` command.
- **Offline-First ML Screening:** Runs fast local vulnerability risk inference without requiring internet access on every push.
- **Bring Your Own LLM:** Switch seamlessly between **Local LLM (Ollama)**, **Google Gemini**, and **xAI Grok** with live model discovery inside the Setup Wizard.

### Zero-Friction Developer Experience
- **Unified Desktop Setup Wizard:** Guided Tkinter interface pre-fills your Git profile, fetches available models on demand, and links directly to the [Interactive Setup Guide](https://preflight-ai-setup-guide.netlify.app).
- **Single-Panel Quickstart CLI:** Running `preflight` or `preflight --help` shows one focused getting-started panel without cluttered boilerplate flags.
- **Multi-Repo Reuse:** Run `preflight init` in any additional repository to inject the hook immediately using your saved profile and credentials.

### Private Live Telemetry Dashboard
- **Real-Time Firestore Hub:** Launch `preflight dashboard` to track pass rates, blocked pushes, risk verdicts, and timestamps live in your browser.
- **Multi-Device Tracking:** Uses a stable OS hardware `device_id` (`MachineGuid` / `machine-id` / `IOPlatformUUID`) with inline device renaming and per-device filtering.
- **Privacy by Architecture:** API keys, Firebase config, and device metadata stay strictly inside `~/.preflight/` on your machine and inside your own Firebase project.

---

## Supported Technologies

| Dimension | Supported Options |
| :--- | :--- |
| **Operating Systems** | Windows 10 / 11, macOS (Apple Silicon & Intel), Linux |
| **Python Runtime** | Python 3.10, 3.11, 3.12, 3.13+ |
| **Local AI Runtime** | **Ollama** (any chat/code model such as `qwen2.5-coder`, `qwen3`, `llama3`, `deepseek-coder`, `mistral`) |
| **Cloud AI Providers** | **Google Gemini API** (via `google-genai` SDK), **xAI Grok API** |
| **Telemetry Database** | **Google Firebase Cloud Firestore** (Free Spark plan supported) |
| **Version Control & Hosts** | Any **Git** repository (GitHub, GitLab, Bitbucket, Azure Repos, self-hosted Git) |
| **Codebases Scanned** | Language-agnostic Git diffs (Python, JavaScript, TypeScript, Java, Go, C/C++, Rust, Kotlin, SQL, YAML, Dockerfiles, and more) |

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **CLI & Terminal UX** | Python 3.10+, Typer, Rich, Colorama |
| **Desktop Setup & Gate UI** | Tkinter (`ttk`), Webbrowser integration |
| **Machine Learning & MLOps** | Scikit-learn, XGBoost, Pandas, Hugging Face Hub, GitHub Actions (automated monthly retraining) |
| **LLM Integrations** | Ollama Python SDK, Google GenAI SDK (`google-genai`), xAI REST API (`requests`) |
| **Validation & Config** | Pydantic v2, OS Hardware ID binding |
| **Telemetry & Dashboard** | Firebase Cloud Firestore, HTML5, Tailwind CSS, Vanilla JS (Light/Dark theme) |
| **Packaging & Distribution** | Hatchling (`pyproject.toml`), PyPI |

---

## Quick Start

> **Visual Walkthrough:** Follow our step-by-step field-by-field [Interactive Setup Guide](https://preflight-ai-setup-guide.netlify.app) (includes clickable Firebase navigation and one-click Firestore rules copy).

### 1. Prerequisites
- **Python 3.10+** and **Git** installed
- One AI backend: [Ollama](https://ollama.com/) installed locally (e.g., `ollama pull qwen2.5-coder:7b`) **or** a **Gemini** / **Grok** API key
- A free [Firebase](https://console.firebase.google.com/) project with **Cloud Firestore** enabled

### 2. Install from PyPI

```bash
pip install preflight-ai-hook
```

Verify the installation:

```bash
preflight
```

### 3. Initialize Inside Your Git Repository

Navigate into any Git repository you want to protect and run:

```bash
preflight init
```

Complete the **Workspace Setup Wizard** (once):
1. **Developer Profile:** Confirm or edit your Name and Email (auto-filled from global Git config).
2. **AI Engine Configuration:** Choose **Local LLM (Ollama)**, **Gemini**, or **Grok**, enter your API key (cloud only), click **Refresh**, and select a model.
3. **Private Telemetry DB (Firebase):** Paste your `apiKey`, `projectId`, `messagingSenderId`, and `appId`, then click **Save & Connect**.

Preflight installs `.git/hooks/pre-push` immediately. Every future `git push` is now protected automatically.

---

## Firebase & Firestore Rules

Preflight stores your push audit history (`reports`) and device aliases (`devices`) exclusively inside your own Firebase project.

### Step 1 — Get Your 4 Web App Credentials
1. Open the [Firebase Console](https://console.firebase.google.com/) and create a dedicated project.
2. Go to **Build → Firestore Database → Create database**.
3. Open **Project Settings (⚙) → Your apps → Add Web App (`</>`)** and copy: `apiKey`, `projectId`, `messagingSenderId`, and `appId`.

### Step 2 — Publish Required Firestore Security Rules (Required Once)

New Firestore databases default to **Production mode** (which blocks all writes with `HTTP 403`) or **Test mode** (which expires automatically after 30 days).

Go to **Firebase Console → Build → Firestore Database → Rules**, replace the existing rules with the scoped snippet below, and click **Publish**:

```javascript
rules_version = '2';
service cloud.firestore {
  match /databases/{database}/documents {
    match /reports/{reportId} {
      allow read, write: if true;
    }
    match /devices/{deviceId} {
      allow read, write: if true;
    }
    match /{document=**} {
      allow read, write: if false;
    }
  }
}
```

> **Security Note:** These rules scope read/write access strictly to Preflight's `reports` and `devices` collections while keeping every other collection locked down. Keep `~/.preflight/firebase.json` private and use a dedicated Firebase project for Preflight telemetry.

---

## CLI Command Reference

| Command | Description |
| :--- | :--- |
| `preflight` | Displays the single quick-start panel with essential commands and Setup Guide link. |
| `preflight init` | Launches the Setup Wizard (first run) and installs `.git/hooks/pre-push` in the current repo. |
| `preflight init --reconfigure` | Re-opens the Setup Wizard to switch AI provider, model, or Firebase settings while keeping your `device_id`. |
| `preflight dashboard` | Opens your live Telemetry Dashboard in the browser and flushes any offline queued logs to Firestore. |
| `preflight run-hook` | Manually executes the ML + LLM security gate on pending changes before pushing. |
| `git push --no-verify` | Bypasses Preflight for a single emergency push (protection resumes automatically on the next push). |

---

## Project Structure

```text
preflight_package/
├── .github/workflows/       # Automated monthly MLOps retraining workflows
├── mlops/
│   ├── train_pipeline.py    # GHSA dataset training & evaluation pipeline
│   ├── pipeline_metrics.json# Logged model validation benchmarks
│   └── requirements-mlops.txt
├── src/preflight/
│   ├── __init__.py          # Package metadata
│   ├── auth.py              # Local config persistence & stable OS device ID binding
│   ├── cli.py               # Typer CLI, Setup Wizard UI, and Dashboard launcher
│   ├── hook_runner.py       # Diff parser, ML inference, LLM review gate & Firestore sync
│   ├── installer.py         # Safe `.git/hooks/pre-push` injection
│   ├── models/              # Local cached ML model workspace
│   └── templates/
│       ├── dashboard.html   # Live Telemetry Dashboard template
│       └── assets/          # Brand logo & interactive scroll assets
├── pyproject.toml           # Hatchling build & dependency specification
└── README.md                # Documentation (GitHub & PyPI)
```

### Local Configuration Files (`~/.preflight/`)

- `~/.preflight/config.json` — Developer profile, AI provider/model, API key, and stable `device_id`
- `~/.preflight/firebase.json` — Your private Firebase web credentials
- `~/.preflight/live_dashboard.html` — Generated local Telemetry Dashboard

---

## Screenshots

### 1. Terminal Quickstart Panel (`preflight`)
![Preflight AI Terminal Quickstart Panel](https://raw.githubusercontent.com/Aaryan-Chavan/preflight-ai-hook/main/assets/screenshots/01-quickstart-cli.png)

### 2. Workspace Setup Wizard (`preflight init`)
![Preflight AI Workspace Setup Wizard](https://raw.githubusercontent.com/Aaryan-Chavan/preflight-ai-hook/main/assets/screenshots/02-setup-wizard.png)

### 3. Live `git push` Terminal Execution & Dual-Layer Review
![Live git push Terminal Execution and Dual-Layer Review](https://raw.githubusercontent.com/Aaryan-Chavan/preflight-ai-hook/main/assets/screenshots/03-git-push-terminal.png)

### 4. Interactive Security Gate Popup (Continue / Cancel)
![Interactive Security Gate Popup](https://raw.githubusercontent.com/Aaryan-Chavan/preflight-ai-hook/main/assets/screenshots/04-security-gate-popup.png)

### 5. Live Telemetry Dashboard — Overview & Metrics
![Live Telemetry Dashboard Overview and Metrics](https://raw.githubusercontent.com/Aaryan-Chavan/preflight-ai-hook/main/assets/screenshots/05-dashboard-overview.png)

### 6. Live Telemetry Dashboard — Projects & Multi-Device Management
![Live Telemetry Dashboard Projects and Multi-Device Management](https://raw.githubusercontent.com/Aaryan-Chavan/preflight-ai-hook/main/assets/screenshots/06-dashboard-projects-devices.png)

### 7. Interactive Setup Guide Website
![Preflight AI Interactive Setup Guide Website](https://raw.githubusercontent.com/Aaryan-Chavan/preflight-ai-hook/main/assets/screenshots/07-setup-guide-website.png)

---

## Author

**Aaryan S Chavan**

> Building pragmatic, local-first AI developer tools and automated security workflows.

<p>
  <a href="https://github.com/Aaryan-Chavan"><img src="https://img.shields.io/badge/GitHub-Aaryan--Chavan-181b22?style=flat-square&logo=github&logoColor=white" alt="GitHub" /></a>
  <a href="https://pypi.org/project/preflight-ai-hook/"><img src="https://img.shields.io/badge/PyPI-preflight--ai--hook-eab308?style=flat-square&logo=pypi&logoColor=181b22&labelColor=181b22" alt="PyPI" /></a>
  <a href="https://preflight-ai-setup-guide.netlify.app"><img src="https://img.shields.io/badge/Setup_Guide-Netlify-38bdf8?style=flat-square&logo=netlify&logoColor=white&labelColor=181b22" alt="Setup Guide" /></a>
  <a href="mailto:Aaryan19chavan@gmail.com"><img src="https://img.shields.io/badge/Email-Aaryan19chavan%40gmail.com-a1a8b5?style=flat-square&logo=gmail&logoColor=white&labelColor=181b22" alt="Email" /></a>
</p>

---

## License & Support

Distributed under the **MIT License**. If **Preflight AI** helps keep your repositories safer, consider leaving a star on [GitHub](https://github.com/Aaryan-Chavan/preflight-ai-hook).
