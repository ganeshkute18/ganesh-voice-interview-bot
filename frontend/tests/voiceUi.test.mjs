import test from 'node:test'
import assert from 'node:assert/strict'
import { candidateDraftStorageKey, canTranscribeRecording, formatRecordingDuration, microphoneErrorMessage, selectRecordingMimeType, shouldDiscardRecordingOnHide, shouldPrepareQuestionAudio } from '../src/lib/voiceUi.js'

test('selects an audio type supported by MediaRecorder and leaves fallback available', () => {
  assert.equal(selectRecordingMimeType(['audio/webm']), 'audio/webm')
  assert.equal(selectRecordingMimeType([]), '')
})

test('microphone failures explain permission and device alternatives', () => {
  assert.match(microphoneErrorMessage('NotAllowedError'), /permission was denied/i)
  assert.match(microphoneErrorMessage('NotFoundError'), /microphone device is available/i)
  assert.match(microphoneErrorMessage('OtherError'), /text/i)
})

test('only confirmed recordings can be transcribed and hidden recordings are discarded', () => {
  assert.equal(canTranscribeRecording({ recordingReady: true, pending: false, canSubmit: true }), true)
  assert.equal(canTranscribeRecording({ recordingReady: true, pending: true, canSubmit: true }), false)
  assert.equal(shouldDiscardRecordingOnHide({ hidden: true, recording: true }), true)
  assert.equal(shouldDiscardRecordingOnHide({ hidden: false, recording: true }), false)
})

test('question speech is generated once per persisted turn and can recover after an error', () => {
  assert.equal(shouldPrepareQuestionAudio({ voiceMode: true, sequence: 3, requestedSequence: 2, enabled: true, pending: false }), true)
  assert.equal(shouldPrepareQuestionAudio({ voiceMode: true, sequence: 3, requestedSequence: 3, enabled: true, pending: false }), false)
  assert.equal(shouldPrepareQuestionAudio({ voiceMode: false, sequence: 3, requestedSequence: 2, enabled: true, pending: false }), false)
  assert.equal(shouldPrepareQuestionAudio({ voiceMode: true, sequence: 3, requestedSequence: 2, enabled: true, pending: true }), false)
})

test('recording duration and per-interview text draft keys are stable', () => {
  assert.equal(formatRecordingDuration(0), '0:00')
  assert.equal(formatRecordingDuration(65), '1:05')
  assert.equal(formatRecordingDuration(-5), '0:00')
  assert.equal(candidateDraftStorageKey(42), 'northstar-candidate-draft-42')
})
