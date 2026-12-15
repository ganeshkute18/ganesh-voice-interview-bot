# Interview engine

## Persisted deterministic flow

The existing `Interview` and `InterviewTurn` records remain the source of truth. Recruiters prepare an immutable plan before interview start (or the candidate start flow prepares one), then the server generates the opening question. Each saved candidate answer is committed first. A subsequent structured model response can request a permitted follow-up, advance to another planned competency, or close. The server validates the output and applies an atomic sequence update. The model cannot set permissions, identifiers, interview status, or application state.

Question repetition, allowed competency IDs, follow-up count, total question count, duration, and state transitions are checked in Python. On provider failure the saved answer and existing progress remain; a candidate can retry the next-question action. The maximum generation request count is reserved atomically before external work, so simultaneous requests cannot exceed the per-interview request budget. Candidate invitation token limits also restrict daily generation activity.

Context includes job requirements, sanitized resume excerpts, persisted plan/progress, and recent conversation. Inputs are bounded, direct candidate identifiers are removed, and resume/answer instructions are treated as untrusted data. Voice transcription feeds the same response endpoint; text entry remains the fallback.

## Evidence-based evaluation

Recruiters may generate an AI draft for completed interviews. Evaluation uses predefined planned competencies (or job skills), sanitized interview answers, and the job description. For each competency, the draft includes a 1–5 rubric score or null, exact answer evidence, evidence sufficiency, strengths, and areas to explore. A quote not present in the submitted answers is rejected. A score with no quote is rejected. No hire/reject recommendation or candidate ranking is generated.

Generated drafts are marked `ai_draft=true` and require recruiter review. Recruiters can edit/override all saved fields; saving marks the assessment as recruiter-reviewed (`ai_draft=false`). The endpoint is recruiter-authenticated, CSRF-protected, ownership-scoped, and rate-limited.

## Limitations

Generated content may still be incomplete or biased and needs human verification. Exact-quote checks prove only that text appeared in an answer, not that the claim is true or that the interpretation is sound. The evaluator has no calibrated confidence model; evidence sufficiency is a qualitative model label. Token counts depend on provider response metadata and may be absent. No live API request was performed while implementing this work.
