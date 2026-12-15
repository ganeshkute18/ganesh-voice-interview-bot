export function candidateInterviewView({ token, loading, hasError, status, scheduledAt, latestSpeaker, now = Date.now() }) {
  if (!token) return 'link_incomplete'
  if (loading) return 'loading'
  if (hasError) return 'access_error'
  if (status === 'completed') return 'completed'
  if (status === 'invited' || status === 'scheduled') {
    return scheduledAt && new Date(scheduledAt).getTime() > now ? 'scheduled' : 'ready'
  }
  if (status === 'in_progress') return latestSpeaker === 'interviewer' ? 'answering' : 'processing'
  return 'access_error'
}

export function candidateInterviewShouldPoll({ hasError, status }) {
  return hasError || status === 'completed' ? false : 15_000
}

export function candidateInterviewCanSubmit({ status, latestSpeaker, submitPending, completePending }) {
  return status === 'in_progress' && latestSpeaker === 'interviewer' && !submitPending && !completePending
}
