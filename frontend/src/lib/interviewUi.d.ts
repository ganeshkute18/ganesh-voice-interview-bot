export type CandidateInterviewView = 'link_incomplete' | 'loading' | 'access_error' | 'completed' | 'scheduled' | 'ready' | 'processing' | 'answering'
export function candidateInterviewView(input: { token: string; loading: boolean; hasError: boolean; status?: string; scheduledAt?: string | null; latestSpeaker?: string; now?: number }): CandidateInterviewView
export function candidateInterviewShouldPoll(input: { hasError: boolean; status?: string }): false | 15000
export function candidateInterviewCanSubmit(input: { status: string; latestSpeaker?: string; submitPending: boolean; completePending: boolean }): boolean
