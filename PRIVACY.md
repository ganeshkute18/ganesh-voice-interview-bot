# Privacy behavior

This application processes the following data:

| Category | Collection and processing | Storage | Current deletion behavior |
| --- | --- | --- | --- |
| Recruiter account | Name, email, password hash, session | SQL database | No recruiter self-service deletion endpoint |
| Candidate profile | Name, contact details, experience, skills, education | SQL database | Deleted only through database/application lifecycle |
| Resume | Uploaded PDF/DOCX and extracted text | Private storage plus SQL extracted text | No candidate-delete endpoint; orphan cleanup is not currently guaranteed |
| Job descriptions | Recruiter-entered role and competency data | SQL database | Job deletion cascades applications/interviews |
| Invitation | Random secret shown once, SHA-256 hash persisted | SQL database | Revocation/expiration updates state; no scheduled purge |
| Interview questions/answers | Interviewer and candidate turns | SQL database | Completed records remain until recruiter/database deletion |
| Audio | Request-scoped media bytes for transcription | Not persisted | Closed and released after request processing |
| Transcripts | Candidate-reviewed text submitted as a turn | SQL database | Remains with interview turn history |
| AI evaluations | Structured model draft plus recruiter edits | SQL database | Remains until interview deletion |
| Recruiter notes | Recruiter-entered candidate text | SQL database | Remains until candidate/interview lifecycle deletion |
| Reports | Recruiter-generated CSV | Generated per request | No server-side report archive |

Candidate text and AI context may be sent to the configured Gemini or Groq provider. Voice audio is sent only to the configured speech/STT provider when the recruiter/operator has enabled and confirmed its free-tier status. Provider terms and API privacy controls must be verified before real use.

The candidate page explains text/voice choice and states that raw audio is not retained. Microphone permission is requested only after a candidate chooses a voice test or recording control.

No personality, emotion, accent, demographic, facial, or protected-characteristic scoring is implemented.
