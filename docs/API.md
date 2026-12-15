# Flask API and interview intelligence

All recruiter endpoints use a session cookie and require authentication. JSON responses use `{ "ok": true, "data": ... }` or `{ "ok": false, "error": { "message": ... } }`. Cookie-authenticated `POST`, `PATCH`, `PUT`, and `DELETE` requests require the CSRF token described below. Candidate interview endpoints authenticate only with an `Authorization: Bearer <token>` header and do not use recruiter cookies. The returned invitation path places the secret in a URL fragment; browsers do not send fragments in HTTP requests or access-log paths. The candidate interview page reads the fragment and passes the token as a bearer header.

## Authentication

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/auth/csrf` | Return a CSRF token for this browser session. |
| POST | `/api/auth/register` | Register and sign in a recruiter. JSON: `name`, `email`, `password` (12–256 characters). |
| POST | `/api/auth/login` | Sign in. JSON: `email`, `password`. |
| POST | `/api/auth/logout` | End the recruiter session. |
| GET | `/api/auth/me` | Return the signed-in recruiter. |

Send the returned `csrf_token` in the `X-CSRFToken` request header for every recruiter write request.
Registration is limited to 5 requests per hour per client address; login and retained legacy AI routes are limited to 10 per minute. Candidate invitation endpoints are limited per client address. Production must set `RATELIMIT_STORAGE_URI` to a shared store such as Redis; local development defaults to in-memory limits.

Required deployment settings include `SECRET_KEY`, PostgreSQL `DATABASE_URL`, the selected provider key/model, explicit free-tier confirmation in zero-cost mode, and `RATELIMIT_STORAGE_URI` (for example, a private Redis URL). See `.env.example` and [AI Provider Setup](AI_PROVIDER_SETUP.md). No model ID defaults to a paid model. `PRIVATE_UPLOAD_DIR` is optional and defaults to `instance/private_uploads`; configure persistent private storage if uploaded resumes must survive instance replacement.

## Jobs

| Method | Path | Purpose |
| --- | --- | --- |
| GET, POST | `/api/jobs` | List the recruiter's jobs; create a job. |
| GET, PATCH, DELETE | `/api/jobs/{job_id}` | Read, update, or delete an owned job. |
| POST | `/api/jobs/{job_id}/activate` | Set status to `active`. |
| POST | `/api/jobs/{job_id}/close` | Set status to `closed`. |

Job fields: `title` and `description` are required; optional fields are `department`, `required_skills` (string array), `preferred_skills` (string array), `experience_required`, and `interview_duration` (5–180 minutes). New jobs default to `draft`.

## Candidates and applications

| Method | Path | Purpose |
| --- | --- | --- |
| GET, POST | `/api/candidates` | List/search candidates; create a candidate. |
| GET, PATCH | `/api/candidates/{candidate_id}` | Read or update an owned candidate. |
| POST | `/api/candidates/upload` | Upload a PDF/DOCX resume as multipart form data. Required form field: `name`; optional: `email`, `phone`, `experience`, `job_id`, and `file`. |
| GET | `/api/candidates/{candidate_id}/resume` | Download the original resume after ownership check. |
| POST | `/api/candidates/{candidate_id}/applications` | Associate a candidate with an owned job. JSON: `job_id`, optional `application_status`. |

Candidate list query parameters: `q`, `job_id`, and `status`. Candidate emails are unique within a recruiter account. Resumes are stored under `PRIVATE_UPLOAD_DIR`, outside Flask's public static directory.

## Interviews

| Method | Path | Purpose |
| --- | --- | --- |
| GET, POST | `/api/interviews` | List owned interviews; create an invitation from an owned `application_id`. Optional `scheduled_at` must be timezone-aware ISO 8601. `expires_in_hours` is 1–720 (default 168). The raw `invitation_token` is returned only at creation. Recruiter UI exposes scheduling and candidate UI exposes an optional microphone check. |
| GET | `/api/interviews/{interview_id}` | Read owned interview state, persisted plan, competency progress, provider metadata, and ordered turns. |
| POST | `/api/interviews/{interview_id}/prepare` | Generate and persist an interview plan for an owned interview that has not started. Requires recruiter session and CSRF. Limited to 5/minute. |
| POST | `/api/interviews/{interview_id}/turns` | Persist an interviewer turn. JSON: `message`. |
| POST | `/api/interviews/{interview_id}/revoke` | Revoke the invitation and cancel the interview. |
| GET | `/api/ai/status` | Authenticated, rate-limited provider/model health via metadata probe. Does not generate text or include keys. |
| GET | `/candidate-api/interviews/{interview_id}` | Validate the bearer invitation and retrieve its interview state/history. |
| POST | `/candidate-api/interviews/{interview_id}/start` | Start or resume the AI interview. Creates a plan if needed and saves the opening question atomically. A scheduled interview cannot start before its timezone-aware `scheduled_at` time (HTTP 409). Limited to 5/minute. |
| POST | `/candidate-api/interviews/{interview_id}/responses` | Save one candidate response and attempt the next contextual question. JSON: `message`, `client_turn_id` (UUID idempotency key). The response remains saved if Groq is unavailable; `next_question_pending` indicates a retry is needed. Limited to 10/minute. |
| POST | `/candidate-api/interviews/{interview_id}/next-question` | Retry generation after a saved response or provider failure. Does not generate a duplicate if a question is already present. Limited to 10/minute. |
| POST | `/candidate-api/interviews/{interview_id}/complete` | Generate and persist a polite closing turn, then complete an in-progress AI interview. Limited to 5/minute. |
| GET | `/candidate-api/interviews/{interview_id}/voice-config` | Return invitation-scoped recording/playback capability, supported STT language codes, and audio limits. Limited to 30/minute. |
| POST | `/candidate-api/interviews/{interview_id}/transcription` | Multipart form with `audio` and optional configured `language`. Validates audio container, MIME, size, duration, and content, then returns a transcript and short-lived signed `voice_receipt`. Audio is not persisted. Limited to 5/minute and 20/hour. |
| POST | `/candidate-api/interviews/{interview_id}/questions/{sequence_number}/audio` | Return generated MP3 for that persisted interviewer turn. Never accepts arbitrary candidate text. Uses private server cache and returns `Cache-Control: private, no-store`. Limited to 5/minute and 30/hour. |

Candidate state responses include a privacy summary naming the configured AI and speech provider categories without exposing credentials or prompts. Raw candidate audio is not retained. Submitted text answers are persisted in interview turns and can be retried by UUID idempotency key after network or provider failures.

## Recruiter dashboard and workspace reports

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/dashboard` | Recruiter-owned dashboard metrics, candidate pipeline counts, and recent candidate/interview activity. |
| POST | `/api/comparisons` | Compare 2–3 candidates applying to the same owned job. JSON: `job_id`, `candidate_ids`. Cross-recruiter and cross-job comparisons are rejected. |
| GET | `/api/reports/workspace.csv` | Download an authorized CSV summary of the recruiter-owned candidate applications and interview statuses. |
| GET | `/api/reports/interviews/{interview_id}/csv` | Download an authorized CSV report containing job/candidate details, paired interview questions and answers, recruiter notes, and evaluation data. |

Candidate profile updates accept `recruiter_notes` as private recruiter-only text, limited to 5,000 characters.

The database stores only SHA-256 hashes of high-entropy invitation tokens. Each request must match both the interview ID and token hash, so changing the ID cannot select another session. Expired or revoked tokens return `410`; unknown or mismatched credentials return `404`.

Scheduled interviews cannot be started before their timezone-aware `scheduled_at` timestamp. The candidate page displays the scheduled time and disables its start action until then; the API enforces the same rule for direct requests. Unscheduled invitations can start immediately.

### AI interview flow

Recruiters may call the owned `prepare` endpoint before the candidate begins. Alternatively, the invitation-authenticated candidate `start` endpoint prepares the plan and the opening question together. Both writes are persisted only after the model output passes schema validation. A started plan is never overwritten. Candidate responses are stored first; the server then generates the next single question. If generation fails, refresh state and call `next-question`; the saved response is not submitted a second time. `client_turn_id` makes response retries idempotent. Conditional updates against the interview turn counter prevent concurrent requests from creating duplicate question sequence numbers.

The plan contains an interview objective, role summary, job-related competencies, question objectives, categories, approximate minutes, and relevant resume areas. Candidate APIs expose progress and the conversation but never the plan, full resume, prompts, or provider metadata. Context is bounded and omits direct identifiers; resume text and answers are passed as untrusted evidence, not instructions. Model output is parsed as JSON and checked server-side. Timeouts and provider retries are bounded; retries are configurable and capped at two. Defaults are two follow-ups per primary question, twelve total questions, 180 minutes maximum, and 12,000 characters per response. No candidate scoring or hiring recommendation is produced.

### Voice interaction

Voice is an optional transport around the same persisted turn history and Phase 4 engine. The browser records one candidate-confirmed response using `MediaRecorder`; it does not use browser speech recognition. `POST transcription` returns recognized text for review. Sending the reviewed transcript uses the ordinary `/responses` endpoint with its usual UUID idempotency key. A signed, short-lived receipt records that the submitted transcript came from the speech provider; editing the transcript makes it a text-origin response. Interviewer questions are synthesized only from persisted interviewer turns. Failed audio playback does not block text reading or responses. Refreshing an active invitation retrieves the same persisted interview state.

The speech-provider contracts are independent from interview orchestration and have separate `SPEECH_TO_TEXT_PROVIDER` and `TEXT_TO_SPEECH_PROVIDER` settings. The supplied adapters currently use Groq STT (`whisper-large-v3-turbo`) and Groq TTS (`canopylabs/orpheus-v1-english`, voice `troy`). Supported STT formats are WebM, Ogg, WAV, MP3, M4A/MP4, and FLAC when their audio duration can be validated. Defaults cap candidate audio at 5 MiB and 90 seconds. Audio is held in the request stream/memory for transcription and not written to candidate storage; request temporary resources are closed by Flask/Werkzeug. STT returns no confidence score because the JSON response used here does not supply one. TTS output is generated MP3 stored in a private cache with a configurable TTL. TTS is currently English-only. Provider timeout/retries are bounded. See `docs/VOICE_INTERVIEW_ARCHITECTURE.md` for data handling and local validation details.

Run the complete Python suite with `.venv/Scripts/python.exe -m unittest discover -s tests -v`. Run the frontend production check with `npm run build` from `frontend/`. The frontend package does not currently define a lint script.
Candidate state polling is read-only and does not increment invitation usage. The usage count records authenticated start, response, and completion actions. Completed interviews reject further turns, responses, and revocation changes.

## Legacy routes

`/chat`, `/generate_question`, `/ask-question`, and `/upload_resume` are retained for the existing interface and require a recruiter session, CSRF token, and rate limit. They are not public candidate invitation APIs.

## Evaluations

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/evaluations` | List evaluations for the recruiter's interviews. |
| GET, PUT | `/api/evaluations/{interview_id}` | Read or save/edit an evaluation for an owned interview. JSON fields: `criterion_scores` object, `strengths` string array, `improvement_areas` string array, and `summary`. |
| POST | `/api/evaluations/{interview_id}/generate` | Generate a recruiter-reviewable AI evidence draft for an owned completed interview. Only exact excerpts from candidate answers are accepted as evidence. Limited to 5/hour. |

AI evaluation responses carry `ai_draft=true`. Saving edits through PUT marks the evaluation as recruiter-reviewed (`ai_draft=false`). AI output is not a hiring decision; recruiters must verify and may override all content.
