# Data retention and deletion

## Implemented

- Recruiter, candidate, application, interview, turn, evaluation, and notes persist in SQL until their database records are deleted.
- Candidate resumes persist under private server storage and extracted text persists in SQL. The storage implementation uses randomized server-side keys.
- Raw candidate audio is not written to disk by the voice orchestration and is closed after the request.
- Generated interviewer speech may be cached in private local storage with a configurable TTL.
- Invitation tokens are never stored in plaintext; only SHA-256 digests are persisted.
- CSV reports are generated in memory and are not server-archived.
- Application logs do not intentionally contain resume text, candidate transcripts, audio, API keys, or full invitation tokens.

## Operational policies still required

- Define and enforce account/candidate/interview deletion procedures.
- Add purge automation for expired/revoked invitations and old interview records if policy requires.
- Configure private, durable, encrypted object storage and database backup retention.
- Define resume deletion cleanup when candidate records are removed.
- Define audit-log retention, if audit logging is enabled for operations.
- Configure shared Redis in production for process-independent rate limiting.

Deleting a job deletes associated application/interview records through database relationships, but candidate profiles remain separate and require their own approved deletion process.
