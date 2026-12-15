# Phase 5 voice interview architecture

## Provider boundary

`SpeechToTextProvider` and `TextToSpeechProvider` are independent service interfaces. The interview planner and engine know nothing about speech vendors. Provider selection is configured separately with `SPEECH_TO_TEXT_PROVIDER` and `TEXT_TO_SPEECH_PROVIDER`; this phase supplies Groq adapters for both.

- STT uses Groq's multipart audio transcription endpoint and the configurable `GROQ_STT_MODEL` (default `whisper-large-v3-turbo`). The configured ISO-639-1 language is passed when present. The adapter returns only transcript text and provider/model identifiers. It does not create a confidence score.
- TTS uses Groq's speech endpoint, `GROQ_TTS_MODEL` (default `canopylabs/orpheus-v1-english`), and `GROQ_TTS_VOICE` (default `troy`). The response must be a non-empty MP3 stream before it can be cached or returned.
- Both adapters use the server-side `GROQ_API_KEY`, bounded timeout, bounded retry count, and safe public errors. Provider adapters are resolved independently through `SPEECH_TO_TEXT_ADAPTERS` and `TEXT_TO_SPEECH_ADAPTERS` Flask configuration maps, with the Groq adapters as defaults. To change or split vendors, register a separate adapter and set the corresponding provider name; the interview engine and frontend API stay unchanged.

Provider API references: [Groq speech-to-text](https://console.groq.com/docs/speech-to-text), [Groq text-to-speech](https://console.groq.com/docs/text-to-speech).

## Conversation lifecycle

1. The invitation bearer token is checked against the interview ID, hash, expiration, revocation, and current status.
2. Starting or resuming calls the existing Phase 4 interview engine. Questions and state transitions remain in `Interview` and ordered `InterviewTurn` records.
3. The browser can request MP3 for a persisted interviewer turn. The API does not accept arbitrary speech text. A private cache stores generated interviewer audio keyed by interview, turn, model, and voice; cache hits avoid repeated TTS calls. Audio responses are `private, no-store` and require the bearer token on every request.
4. A candidate records one response, reviews the recording, and explicitly requests transcription. The browser uploads a bounded media file; the server validates MIME/container agreement, integrity, duration and size, then sends it to STT. It returns transcript text and a short-lived signed provenance receipt. The response audio remains in the request stream/memory and is not written to candidate storage.
5. The candidate reviews or edits the transcript and submits it to the existing `/responses` endpoint. The receipt marks an unchanged STT transcript as voice-originated. Edited text is recorded as text-originated. Both use the same UUID idempotency key, atomic turn sequence, and Phase 4 next-question generation.
6. A provider failure does not add an interview turn or advance state. The recording stays locally available for a retry while the page remains open; typed input is always available. If response persistence succeeds but question generation fails, the candidate can retry the existing `next-question` pathway.
7. Refreshing an active invitation reloads the persisted turns and progress. The candidate can replay the latest question or continue in text. Completed/revoked/expired invitations reject writes and speech operations.

## Audio validation and privacy

- Upload types: `audio/webm`, `audio/ogg`, `audio/wav`, `audio/mpeg`, `audio/mp4`, and `audio/flac`. The declared type must match the file signature. Duration is read from the container; malformed files or unmeasurable durations are rejected.
- Defaults: 5 MiB candidate audio, 90 seconds, 5 MiB TTS output. App-level request cap remains 10 MiB. These can be configured within server-enforced ceilings.
- The frontend stops the microphone when recording stops, the page is hidden, the device ends, or the component unmounts. It never sends partial recordings without the candidate pressing **Transcribe recording**. Browser permission errors, unsupported recording, STT errors, and TTS errors leave the text input usable.
- Raw candidate audio is not stored in SQL, private resume storage, the generated speech cache, frontend assets, or application logs. Werkzeug's per-request upload stream is closed when request processing finishes. Transcripts are sensitive interview text and are saved only when the candidate submits them through the existing interview response endpoint.
- The generated-question speech cache contains interviewer audio only, is private under `PRIVATE_UPLOAD_DIR/speech_cache`, and stale entries are removed when requested again after their TTL. An expired or inaccessible cache falls back to regeneration or visible question text.
- Speech is used only to recognize the words said and read interviewer questions. The application does not infer or score emotion, personality, honesty, confidence, accent, protected characteristics, or vocal qualities.

## API and configuration

See [`API.md`](API.md). Voice routes are invitation-token authenticated and rate limited. STT returns `transcript`, `language`, `duration_seconds`, and `voice_receipt`; it returns confidence only if a provider adapter explicitly supplies a documented confidence value. Current Groq JSON transcription does not supply one. TTS returns browser-playable MP3 bytes for a saved interviewer turn.

Required for real provider calls: `GROQ_API_KEY`. Provider and model settings are in `.env.example`; local test suites mock all external speech-provider calls. Production remains on the existing Flask/Render service with PostgreSQL, shared Redis rate limiting, and private resume storage.

## Known limitations

- The current STT adapter transcribes after recording stops; it does not stream interim words while the candidate speaks.
- The configured Groq Orpheus TTS adapter currently supports English speech. STT supports provider-supported language codes configured with `VOICE_SUPPORTED_LANGUAGES`; it does not translate responses.
- Provider calls are mocked in automated tests. This repository run does not verify a live Groq account, model access, production browser microphones, or Render deployment settings. Configure provider access and validate in a private staging interview before rollout.
- A browser can block automatic audio playback. Candidates can press the audio player's Play control, and the question text and text interview remain available.
- The candidate preparation screen explains duration, voice/text alternatives, microphone permission, and provider/privacy behavior before the interview starts. Microphone access is not requested automatically.
- Text drafts are stored only in browser local storage per interview until submission, allowing a page refresh or interrupted network request to preserve an unfinished answer. Submitted answers are persisted in SQL and retried by UUID idempotency key.
