export function selectRecordingMimeType(supportedTypes: string[]): string
export function microphoneErrorMessage(errorName: string): string
export function canTranscribeRecording(input: { recordingReady: boolean; pending: boolean; canSubmit: boolean }): boolean
export function shouldDiscardRecordingOnHide(input: { hidden: boolean; recording: boolean }): boolean
export function shouldPrepareQuestionAudio(input: { voiceMode: boolean; sequence?: number; requestedSequence: number | null; enabled: boolean; pending: boolean }): boolean
export function formatRecordingDuration(elapsedSeconds: number): string
export function candidateDraftStorageKey(interviewId: number): string
