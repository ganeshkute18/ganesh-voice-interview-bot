import test from 'node:test'
import assert from 'node:assert/strict'
import { candidateInterviewCanSubmit, candidateInterviewShouldPoll, candidateInterviewView } from '../src/lib/interviewUi.js'

const view = (overrides = {}) => candidateInterviewView({
  token: 'invitation-token', loading: false, hasError: false, status: 'in_progress',
  latestSpeaker: 'interviewer', now: Date.parse('2026-12-13T00:00:00Z'), ...overrides,
})

test('shows explicit link, loading, and access error states', () => {
  assert.equal(view({ token: '' }), 'link_incomplete')
  assert.equal(view({ loading: true }), 'loading')
  assert.equal(view({ hasError: true }), 'access_error')
})

test('blocks start before the scheduled time and enables it afterward', () => {
  assert.equal(view({ status: 'scheduled', scheduledAt: '2026-12-13T01:00:00Z' }), 'scheduled')
  assert.equal(view({ status: 'scheduled', scheduledAt: '2026-12-12T23:00:00Z' }), 'ready')
  assert.equal(view({ status: 'invited' }), 'ready')
})

test('shows one answer state or processing state from the persisted last turn', () => {
  assert.equal(view({ latestSpeaker: 'interviewer' }), 'answering')
  assert.equal(view({ latestSpeaker: 'candidate' }), 'processing')
  assert.equal(view({ latestSpeaker: undefined }), 'processing')
  assert.equal(view({ status: 'completed' }), 'completed')
})

test('prevents duplicate submissions during pending writes and only accepts interviewer turns', () => {
  const valid = { status: 'in_progress', latestSpeaker: 'interviewer', submitPending: false, completePending: false }
  assert.equal(candidateInterviewCanSubmit(valid), true)
  assert.equal(candidateInterviewCanSubmit({ ...valid, submitPending: true }), false)
  assert.equal(candidateInterviewCanSubmit({ ...valid, completePending: true }), false)
  assert.equal(candidateInterviewCanSubmit({ ...valid, latestSpeaker: 'candidate' }), false)
  assert.equal(candidateInterviewCanSubmit({ ...valid, status: 'completed' }), false)
})

test('stops polling for completed and inaccessible invitations', () => {
  assert.equal(candidateInterviewShouldPoll({ hasError: false, status: 'in_progress' }), 15_000)
  assert.equal(candidateInterviewShouldPoll({ hasError: true, status: 'in_progress' }), false)
  assert.equal(candidateInterviewShouldPoll({ hasError: false, status: 'completed' }), false)
})
