# Northstar recruiter workspace

Ganesh Voice Interview Bot is a recruiter workspace for managing open roles, candidate profiles, interviews, and human-written evaluations. The Phase 3 interface is built with React, TypeScript, Vite, Tailwind CSS, React Router, TanStack Query, React Hook Form, Zod, Lucide, and Recharts. It uses the existing Flask APIs and SQLAlchemy database.

## Recruiter workspace

- **Overview:** live counts and activity charts derived from this recruiter's stored records.
- **Jobs:** create, update, activate, close, delete, and review applications for roles.
- **Candidates:** search and filter candidate profiles, add candidates, upload PDF/DOCX resumes, and download resumes through the private ownership-checked endpoint.
- **Interviews:** create candidate invitation links, view ordered conversation history, add interviewer questions, draft questions with the retained Groq endpoint, and revoke an invitation.
- **Contextual AI interviews:** prepare a candidate-specific competency plan, then conduct a persisted text interview with one question at a time and bounded contextual follow-ups. Questions use only the owned job, candidate resume, plan, and prior turns.
- **Voice interviews:** candidates may hear persisted AI questions, record individual answers, review server-generated transcripts, and submit them through the same persisted interview engine as typed answers.
- **Evaluations:** save recruiter-entered criterion notes, strengths, areas to explore, and a summary.
- **Candidate comparison:** compare up to three real candidate profiles side by side without ranking or fabricated scores.
- **Reports:** view counts from persisted records and export application/interview data to CSV.
- **Settings:** see the signed-in recruiter profile and switch between light and dark themes.

Candidate invitation URLs open a separate response page. The page reads the one-time token from the URL fragment and uses the bearer-token candidate API. Recruiters authenticate with the existing session cookie and CSRF protection. The legacy interview console remains available at `/legacy`.

Candidates receive a secure preparation and interview room: instructions, duration, text/voice choice, optional microphone testing, persisted answers, next-question retries, and completion confirmation are handled in the invitation page. Text drafts remain in browser local storage until submitted, while raw recordings are request-scoped and not retained.

Recruiters can prepare an AI interview plan from the interview detail page; a candidate starting an unprepared invitation also triggers plan generation. The plan is saved before use and cannot be replaced after the interview starts. Candidate responses are persisted before the next question is generated, so a provider failure never loses an answer; the candidate can retry the pending question. The engine allows two follow-ups per primary question, at most twelve questions, a maximum of 180 minutes, and responses up to 12,000 characters by default. Each job's configured interview duration may impose a lower limit.

Scheduled candidate interviews become startable at their configured time. Both the candidate page and Flask API prevent early starts; invitations without a schedule can start immediately.

Recruiters can set an optional interview start time when creating an invitation from a job's Applications table. Candidates can optionally test microphone access before starting; microphone denial or an unavailable browser device does not prevent text responses.

The application does not seed example candidates, jobs, interviews, evaluation results, or analytics. Empty states appear until recruiters add records.

The recruiter dashboard is calculated by owned database records: active jobs, candidates, interviews, completed interviews, evaluations awaiting review, upcoming scheduled interviews, candidate pipeline stages, and recent activity.

## Local development

Use Node.js 22.12 or newer and Python 3.11 or newer.

1. Create a Python virtual environment, install requirements, and start the Flask service:

   ```powershell
   py -3.11 -m venv .venv
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   .venv\Scripts\python.exe -m flask --app app db upgrade
   .venv\Scripts\python.exe -m flask --app app run --port 5000
   ```

2. In another terminal, install frontend dependencies and start Vite:

   ```powershell
   cd frontend
   npm ci
   npm run dev
   ```

Vite proxies `/api` and `/candidate-api` to `http://127.0.0.1:5000`. Open the Vite URL it prints. Register a recruiter account to begin. A password must be at least 12 characters.

Local development uses SQLite by default and does not require Azure credentials or an AI provider key. AI generation and paid speech services remain disabled until a provider key and an explicit free-tier confirmation are configured on the Flask server. The confirmation is an operator assertion; verify provider billing settings before enabling it.

To produce the deployment bundle:

```powershell
cd frontend
npm ci
npm run build
```

The generated `frontend/dist` bundle is checked in so the existing Python-only Render web service can serve the React app without changing its runtime or start command. Rebuild and commit that bundle whenever frontend source changes.

## Render deployment

The existing single Flask/Gunicorn Render service remains the web runtime. Flask serves the built React app at `/` and its static assets from `frontend/dist`; API requests remain same-origin. Keep the service's current Python build and start commands:

```text
Build: pip install -r requirements.txt && flask --app app db upgrade
Start: gunicorn app:app
```

Configure `SECRET_KEY`, PostgreSQL `DATABASE_URL`, and a shared Redis `RATELIMIT_STORAGE_URI` in Render. LLM provider keys stay server-side; see [AI Provider Setup](docs/AI_PROVIDER_SETUP.md) and [AI Cost and Quotas](docs/AI_COST_AND_QUOTAS.md). Zero-cost mode is enabled by default and blocks calls until an operator confirms the provider free tier. Speech is also gated; text fallback remains available. Set `PRIVATE_UPLOAD_DIR` to private persistent storage if uploaded resumes must survive instance replacement. The backend rejects SQLite and in-memory rate-limit storage in production.

LLM provider, models, timeout, bounded retries, input/output limits, per-interview call budget, and free-tier guards use the `LLM_*`, `GEMINI_*`, and `GROQ_*` settings in `.env.example`. The recruiter AI settings page reports provider/model availability. See [AI Architecture](docs/AI_ARCHITECTURE.md) and [Interview Engine](docs/INTERVIEW_ENGINE.md). STT and TTS providers are selected independently; `SPEECH_ZERO_COST_MODE` gates paid speech APIs unless a free tier is confirmed. Candidate recordings are processed in request memory and never retained. Question audio cache files contain only generated interviewer speech and are private, expire by TTL, and are not exposed by public URLs. No API credential or prompt is returned to the browser.

When frontend code changes, run `npm ci && npm run build` from `frontend/` and commit the refreshed `frontend/dist` files with the source. This keeps the current Python runtime deployment self-contained.

## Backend API and configuration

Cookie-authenticated recruiter API writes require the CSRF token returned by `GET /api/auth/csrf`. Recruiter and candidate invitation authentication are separate. Candidate invitation tokens are not stored in plaintext. Resume downloads remain private to the owning recruiter.

See [docs/API.md](docs/API.md) for endpoint paths, payloads, invitation lifecycles, and rate limits.

Required production environment variables:

- `SECRET_KEY`: stable secret for session cookies and CSRF.
- `DATABASE_URL`: PostgreSQL on Render; SQLite defaults are for local development.
- `RATELIMIT_STORAGE_URI`: shared store such as the Render Redis/Key Value URL.
- `LLM_PROVIDER`: `gemini` or `groq`.
- `GEMINI_API_KEY` and `GEMINI_MODEL` for Gemini, or `GROQ_API_KEY` and `GROQ_MODEL` for Groq/fallback.
- `LLM_GEMINI_BILLING_TIER` / `LLM_GROQ_BILLING_TIER`: keep `unknown` until the provider dashboard confirms free-tier status.
- `PRIVATE_UPLOAD_DIR`: optional private disk/storage path for original resumes.

## Scope notes

Evaluations remain recruiter-entered; the AI interviewer asks job-related questions and does not score candidates or recommend hiring decisions. Speech is used only to transcribe spoken words and synthesize interviewer questions. The current TTS adapter speaks English; STT language codes are configurable. Transcription begins after the candidate stops a recording; live interim transcription is not included. Email delivery and calendar synchronization are not included in this phase.

Run Python tests with `.venv\Scripts\python.exe -m unittest discover -s tests -v`, frontend behavior tests with `npm test`, and type/build checks with `npm run build`. The frontend has no lint script configured. See [docs/INTERVIEW_AI_ARCHITECTURE.md](docs/INTERVIEW_AI_ARCHITECTURE.md) for the engine state flow and data boundaries.

## Security and privacy

See [SECURITY.md](SECURITY.md) for vulnerability reporting and implemented controls, [PRIVACY.md](PRIVACY.md) for data lifecycle behavior, [DATA_RETENTION.md](DATA_RETENTION.md) for retention/deletion limitations, and [THREAT_MODEL.md](THREAT_MODEL.md) for assets, trust boundaries, and residual risks.

## Azure deployment foundation

Deployment templates and documentation are under [infra/](infra/) and [docs/azure-architecture.md](docs/azure-architecture.md). The repository does not provision Azure resources. Deployment requires manual Azure approval and GitHub OIDC environment configuration. See [docs/azure-deployment-guide.md](docs/azure-deployment-guide.md), [docs/azure-cost-estimate.md](docs/azure-cost-estimate.md), [docs/azure-rollback-and-cleanup.md](docs/azure-rollback-and-cleanup.md), and [docs/github-oidc-setup.md](docs/github-oidc-setup.md).

The critical Phase 10.1 readiness review is [docs/azure-readiness-review.md](docs/azure-readiness-review.md).
