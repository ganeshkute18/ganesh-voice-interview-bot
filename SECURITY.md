# Security policy

## Reporting vulnerabilities

Report suspected vulnerabilities privately to the repository owner at `ganeshkute18@users.noreply.github.com`. Do not publish credentials, candidate data, or a working exploit in a public issue. Include affected endpoints/files, reproduction steps using synthetic data, impact, and suggested remediation.

The maintainer should acknowledge reports, assess severity, develop a fix, test it, and publish a coordinated security update. This document does not imply formal certification or a guaranteed response time.

## Implemented controls

- Recruiter sessions use Flask-Login, HTTP-only cookies, SameSite=Lax, CSRF protection for recruiter writes, and 30-minute permanent-session lifetime.
- Recruiter-specific resources are queried with recruiter ownership constraints.
- Candidate invitations use cryptographically secure random tokens, SHA-256 token hashes at rest, expiration, revocation, and interview-ID binding.
- Resumes are stored outside public static routes under private storage with randomized server-side keys.
- Candidate audio is validated, bounded, processed in request memory, and is not retained by the application.
- AI context is bounded, provider outputs are schema-validated, evidence quotes are checked, and free-tier guards block automatic paid fallback.
- CSV reports neutralize spreadsheet formula prefixes in untrusted exported values.
- API and candidate routes use no-store caching, security headers, and request IDs.

## Secure configuration

Set `SECRET_KEY`, PostgreSQL `DATABASE_URL`, and shared `RATELIMIT_STORAGE_URI` explicitly in production. Keep provider keys only in server-side environment/secret storage. Never place secrets in frontend environment variables or source control.

## Residual risks

- No formal penetration test or live-provider/browser/microphone test has been performed.
- SQLite and process-local rate limiting are unsuitable for production; production rejects these configurations.
- PDF/DOCX parser libraries may have parser-specific denial-of-service or malformed-file risks; strict request limits and private deployment are required.
- Local private disk is not durable or encrypted storage; production should use encrypted private object storage.
