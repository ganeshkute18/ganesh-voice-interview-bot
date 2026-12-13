# Phase 2 API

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

Required deployment settings include `SECRET_KEY`, PostgreSQL `DATABASE_URL`, `GROQ_API_KEY` for retained legacy AI routes, and `RATELIMIT_STORAGE_URI` (for example, a private Redis URL). `PRIVATE_UPLOAD_DIR` is optional and defaults to `instance/private_uploads`; configure persistent private storage if uploaded resumes must survive instance replacement.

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
| GET, POST | `/api/interviews` | List owned interviews; create an invitation from an owned `application_id`. Optional `scheduled_at` must be timezone-aware ISO 8601. `expires_in_hours` is 1–720 (default 168). The raw `invitation_token` is returned only at creation. |
| GET | `/api/interviews/{interview_id}` | Read owned interview state and ordered turns. |
| POST | `/api/interviews/{interview_id}/turns` | Persist an interviewer turn. JSON: `message`. |
| POST | `/api/interviews/{interview_id}/revoke` | Revoke the invitation and cancel the interview. |
| GET | `/candidate-api/interviews/{interview_id}` | Validate the bearer invitation and retrieve its interview state/history. |
| POST | `/candidate-api/interviews/{interview_id}/start` | Start or resume the invited interview. A scheduled interview cannot start before its timezone-aware `scheduled_at` time (HTTP 409). |
| POST | `/candidate-api/interviews/{interview_id}/responses` | Save one candidate response. JSON: `message`. |
| POST | `/candidate-api/interviews/{interview_id}/complete` | Complete an in-progress interview. |

The database stores only SHA-256 hashes of high-entropy invitation tokens. Each request must match both the interview ID and token hash, so changing the ID cannot select another session. Expired or revoked tokens return `410`; unknown or mismatched credentials return `404`.

Scheduled interviews cannot be started before their timezone-aware `scheduled_at` timestamp. The candidate page displays the scheduled time and disables its start action until then; the API enforces the same rule for direct requests. Unscheduled invitations can start immediately.
Candidate state polling is read-only and does not increment invitation usage. The usage count records authenticated start, response, and completion actions. Completed interviews reject further turns, responses, and revocation changes.

## Legacy routes

`/chat`, `/generate_question`, `/ask-question`, and `/upload_resume` are retained for the existing interface and require a recruiter session, CSRF token, and rate limit. They are not public candidate invitation APIs.

## Evaluations

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/evaluations` | List evaluations for the recruiter's interviews. |
| GET, PUT | `/api/evaluations/{interview_id}` | Read or save/edit an evaluation for an owned interview. JSON fields: `criterion_scores` object, `strengths` string array, `improvement_areas` string array, and `summary`. |

Evaluation writes are recruiter-entered or service-provided data; Phase 2 does not generate an AI assessment.
