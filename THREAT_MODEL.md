# Threat model

## Assets

- Recruiter credentials and sessions
- Candidate personal profiles and resumes
- Interview invitations and candidate answers
- Voice recordings/transcripts
- AI prompts/provider configuration
- Evaluations, recruiter notes, and reports
- Private upload storage and database

## Trust boundaries

- Browser/recruiter to Flask session/CSRF boundary
- Invitation URL/bearer-token to candidate API boundary
- Flask service to SQLAlchemy/database
- Flask service to private local/object storage
- Flask service to Gemini/Groq STT/TTS adapters
- Candidate content to model providers

## Threat actors

- Unauthorized external users
- Compromised recruiter accounts
- Candidates attempting to access other interviews
- Malicious uploaded PDF/DOCX/audio content
- Prompt-injection content embedded in resumes or answers
- Spreadsheet users opening exported untrusted CSV files

## Main attack scenarios

- Cross-recruiter direct-object access
- Stolen or guessed bearer invitation tokens
- Stolen recruiter cookies or CSRF bypass
- Resume path traversal or executable upload
- Oversized/malformed audio upload
- Provider credential disclosure
- Formula injection from candidate-controlled CSV exports
- Prompt injection or fabricated AI evidence
- Brute-force login or invitation abuse

## Existing controls

- Recruiter ownership filters on recruiter resources
- Password hashing, rate limits, CSRF, HTTP-only/SameSite cookies
- Bearer tokens hashed at rest and bound to one interview
- 10 MiB request limit and audio size/duration/MIME validation
- Private server storage and server-generated filenames
- Bounded AI context, retries, output schemas, evidence quote validation
- Zero-cost/free-tier guards and sanitized provider errors
- Security headers, no-store API responses, request IDs
- CSV formula-prefix neutralization

## Residual risks

- No formal penetration test or browser automation run
- No live provider or PostgreSQL testing
- No production object-storage/blob identity integration
- Audit log retention and candidate deletion policies require operations
- React CSP can require further tightening after deployment testing
