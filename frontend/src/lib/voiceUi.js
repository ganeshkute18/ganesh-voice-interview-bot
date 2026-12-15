export function selectRecordingMimeType(supportedTypes) {
  return ['audio/webm;codecs=opus', 'audio/webm', 'audio/ogg;codecs=opus', 'audio/mp4'].find((type) => supportedTypes.includes(type)) ?? ''
}

export function microphoneErrorMessage(errorName) {
  if (errorName === 'NotAllowedError' || errorName === 'SecurityError') return 'Microphone permission was denied. Allow microphone access or use text input.'
  if (errorName === 'NotFoundError' || errorName === 'NotReadableError' || errorName === 'AbortError') return 'No working microphone device is available. Connect a microphone or use text input.'
  return 'Microphone setup failed. Check your device and continue by voice or text.'
}

export function canTranscribeRecording({ recordingReady, pending, canSubmit }) {
  return Boolean(recordingReady && !pending && canSubmit)
}

export function shouldDiscardRecordingOnHide({ hidden, recording }) {
  return Boolean(hidden && recording)
}

export function shouldPrepareQuestionAudio({ voiceMode, sequence, requestedSequence, enabled, pending }) {
  return Boolean(voiceMode && enabled && Number.isInteger(sequence) && sequence !== requestedSequence && !pending)
}

export function formatRecordingDuration(elapsedSeconds) {
  const seconds = Math.max(0, Math.floor(Number(elapsedSeconds) || 0))
  const minutes = Math.floor(seconds / 60)
  return `${minutes}:${String(seconds % 60).padStart(2, '0')}`
}

export function candidateDraftStorageKey(interviewId) {
  return `northstar-candidate-draft-${interviewId}`
}
