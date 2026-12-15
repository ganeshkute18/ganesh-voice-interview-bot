# Contextual interview engine

Phase 4 extends the current Flask blueprints, SQLAlchemy `Interview`/`InterviewTurn` records, invitation bearer tokens, recruiter sessions, private resume storage, and React candidate page. It does not add a second interview model or authentication system.

## Components

- `services/interview_planner.py` asks the configured Gemini/Groq provider for a candidate/job-specific plan and validates its competencies, category identifiers, time allocations, and question objectives.
- `services/interview_context.py` creates bounded JSON context from the interview's owned job, candidate professional details, persisted plan, progress, and recent turns. It omits direct candidate identifiers and redacts contact and sensitive demographic lines in resume text.
- `services/interview_prompts.py` contains separate planner, opening-question, and adaptive next-step system instructions. Resume and response content is provided as untrusted JSON data.
- `services/interview_validation.py` rejects malformed plans, identifiers outside the plan, overlong or multi-question output, invalid categories/actions, and direct questions about protected or irrelevant personal topics.
- `services/llm_client.py` selects the configured Gemini/Groq adapter, keeps keys server-side, enforces zero-cost mode and token/request limits, performs bounded retries, and maps provider errors safely. `services/groq_client.py` remains a compatibility import path. Provider metadata includes usage counters, not prompts or response bodies.
- `services/interview_engine.py` performs plan persistence, initial start, next-step decisions, duplicate detection, progress updates, closing, and conditional turn commits.

## State and transaction flow

The `d4f59bc621a7` migration adds the JSON interview plan, stage and competency identifiers, question/follow-up counts, covered competencies, progress, generation metadata, turn metadata, and a candidate response idempotency key. Existing interview rows receive safe defaults.

Plan and question generation happen before the state transition is committed. A conditional update checks the expected interview status and `turn_sequence`; the interviewer turn and progress transition commit in the same database transaction. This lets concurrent starts or next-question requests perform redundant provider work at worst, while only one result can advance persisted state. Candidate responses use the same expected sequence and a unique `(interview_id, client_turn_id)` key.

Response writes commit before the following provider request. If that request fails, the answer remains in the conversation, the interview counters and stage are not advanced, and the candidate can retry `next-question`. A repeated response UUID returns the original saved turn. Starting an invitation without a prepared plan generates the plan and opening question first, then persists plan, start status, and opening turn atomically. Candidate-requested early completion generates and persists a closing turn before marking the interview complete. An atomic per-interview budget reservation prevents concurrent provider work from exceeding its configured request ceiling.

## Trust boundaries

Recruiter plan preparation requires recruiter authentication, CSRF protection, and job ownership. Candidate operations require the invitation token hash to match both interview ID and token. The candidate API returns only the job introduction, candidate's own display name, turns, and progress; it does not return the resume, plan, provider metadata, or prompts. Groq output cannot set authorization or status fields; only validated structured actions are mapped to deterministic server state transitions.

No personality, emotion, honesty, confidence, ranking, or hiring recommendation is generated. A separate recruiter-triggered evidence evaluation is an editable AI draft and validates quotes against saved candidate answers; see [INTERVIEW_ENGINE.md](INTERVIEW_ENGINE.md). Optional speech transport is documented in [VOICE_INTERVIEW_ARCHITECTURE.md](VOICE_INTERVIEW_ARCHITECTURE.md); speech providers are gated by free-tier confirmation in zero-cost mode. The Phase 4 interview engine remains its single source of interview state. Email and calendar integrations are not included.
