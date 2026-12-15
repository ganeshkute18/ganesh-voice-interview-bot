import type {
  ApiEnvelope,
  AIProviderStatus,
  RecruiterDashboard,
  CandidateComparison,
  Candidate,
  CandidateInterviewState,
  CandidateTranscription,
  CandidateVoiceConfig,
  Evaluation,
  Interview,
  InvitationCreated,
  Job,
  Recruiter,
} from '../types'

const API_BASE = ''
let csrfToken: string | null = null

export class ApiError extends Error {
  readonly status: number
  constructor(message: string, status: number) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

async function getCsrfToken(): Promise<string> {
  if (csrfToken) return csrfToken
  const response = await fetch(`${API_BASE}/api/auth/csrf`, { credentials: 'include' })
  const body = (await response.json()) as ApiEnvelope<{ csrf_token: string }>
  if (!response.ok || !body.data) throw new ApiError(body.error?.message ?? 'Unable to start a secure session.', response.status)
  csrfToken = body.data.csrf_token
  return csrfToken
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers)
  if (init.body && !(init.body instanceof FormData)) headers.set('Content-Type', 'application/json')
  if (init.method && !path.startsWith('/candidate-api/') && !['GET', 'HEAD', 'OPTIONS'].includes(init.method.toUpperCase())) {
    headers.set('X-CSRFToken', await getCsrfToken())
  }
  const response = await fetch(`${API_BASE}${path}`, { ...init, headers, credentials: 'include' })
  const body = (await response.json().catch(() => ({}))) as ApiEnvelope<T>
  if (!response.ok || body.ok === false) {
    if (response.status === 401) csrfToken = null
    throw new ApiError(body.error?.message ?? 'The request could not be completed.', response.status)
  }
  return body.data as T
}

const params = (values: Record<string, string | number | undefined>) => {
  const search = new URLSearchParams()
  Object.entries(values).forEach(([key, value]) => {
    if (value !== undefined && value !== '') search.set(key, String(value))
  })
  const query = search.toString()
  return query ? `?${query}` : ''
}

export const api = {
  dashboard: () => request<RecruiterDashboard>('/api/dashboard'),
  compareCandidates: (job_id: number, candidate_ids: number[]) => request<CandidateComparison>('/api/comparisons', { method: 'POST', body: JSON.stringify({ job_id, candidate_ids }) }),
  interviewReportCsv: async (interviewId: number): Promise<Blob> => {
    const response = await fetch(`${API_BASE}/api/reports/interviews/${interviewId}/csv`, { credentials: 'include' })
    if (!response.ok) throw new ApiError('The interview report could not be downloaded.', response.status)
    return response.blob()
  },
  workspaceReportCsv: async (): Promise<Blob> => {
    const response = await fetch(`${API_BASE}/api/reports/workspace.csv`, { credentials: 'include' })
    if (!response.ok) throw new ApiError('The workspace report could not be downloaded.', response.status)
    return response.blob()
  },
  aiStatus: () => request<AIProviderStatus>('/api/ai/status'),
  me: () => request<Recruiter>('/api/auth/me'),
  login: (body: { email: string; password: string }) => request<Recruiter>('/api/auth/login', { method: 'POST', body: JSON.stringify(body) }),
  register: (body: { name: string; email: string; password: string }) => request<Recruiter>('/api/auth/register', { method: 'POST', body: JSON.stringify(body) }),
  logout: async () => { const result = await request<{ message: string }>('/api/auth/logout', { method: 'POST', body: '{}' }); csrfToken = null; return result },
  jobs: () => request<Job[]>('/api/jobs'),
  job: (id: number) => request<Job>(`/api/jobs/${id}`),
  createJob: (body: Partial<Job>) => request<Job>('/api/jobs', { method: 'POST', body: JSON.stringify(body) }),
  updateJob: (id: number, body: Partial<Job>) => request<Job>(`/api/jobs/${id}`, { method: 'PATCH', body: JSON.stringify(body) }),
  deleteJob: (id: number) => request<{ deleted: boolean }>(`/api/jobs/${id}`, { method: 'DELETE' }),
  activateJob: (id: number) => request<Job>(`/api/jobs/${id}/activate`, { method: 'POST', body: '{}' }),
  closeJob: (id: number) => request<Job>(`/api/jobs/${id}/close`, { method: 'POST', body: '{}' }),
  candidates: (filters: { q?: string; job_id?: number; status?: string } = {}) => request<Candidate[]>(`/api/candidates${params(filters)}`),
  candidate: (id: number) => request<Candidate>(`/api/candidates/${id}`),
  createCandidate: (body: Partial<Candidate>) => request<Candidate>('/api/candidates', { method: 'POST', body: JSON.stringify(body) }),
  updateCandidate: (id: number, body: Partial<Candidate>) => request<Candidate>(`/api/candidates/${id}`, { method: 'PATCH', body: JSON.stringify(body) }),
  uploadCandidate: (form: FormData) => request<Candidate>('/api/candidates/upload', { method: 'POST', body: form }),
  associateCandidate: (id: number, job_id: number, application_status = 'new') => request<{ id: number; candidate_id: number; job_id: number; application_status: string }>(`/api/candidates/${id}/applications`, { method: 'POST', body: JSON.stringify({ job_id, application_status }) }),
  downloadResume: async (id: number): Promise<Blob> => {
    const response = await fetch(`${API_BASE}/api/candidates/${id}/resume`, { credentials: 'include' })
    if (!response.ok) throw new ApiError('The resume could not be downloaded.', response.status)
    return response.blob()
  },
  interviews: () => request<Interview[]>('/api/interviews'),
  interview: (id: number) => request<Interview & { turns: NonNullable<Interview['turns']> }>(`/api/interviews/${id}`),
  createInterview: (application_id: number, scheduled_at?: string) => request<InvitationCreated>('/api/interviews', { method: 'POST', body: JSON.stringify({ application_id, ...(scheduled_at ? { scheduled_at } : {}) }) }),
  addInterviewerTurn: (id: number, message: string) => request<unknown>(`/api/interviews/${id}/turns`, { method: 'POST', body: JSON.stringify({ message }) }),
  askInterviewQuestion: async (resume_text: string, job: { role: string; description: string; skills: string[] }, previous_answers: string[]) => {
    const response = await fetch(`${API_BASE}/ask-question`, {
      method: 'POST', credentials: 'include', headers: { 'Content-Type': 'application/json', 'X-CSRFToken': await getCsrfToken() },
      body: JSON.stringify({ resume_text, job, previous_answers }),
    })
    const body = await response.json().catch(() => ({})) as { question?: string; error?: string | { message?: string } }
    if (!response.ok || !body.question) {
      const message = typeof body.error === 'string' ? body.error : body.error?.message
      throw new ApiError(message ?? 'Unable to draft a question. Check the configured AI provider.', response.status)
    }
    return body.question
  },
  revokeInterview: (id: number) => request<Interview>(`/api/interviews/${id}/revoke`, { method: 'POST', body: '{}' }),
  evaluations: () => request<Evaluation[]>('/api/evaluations'),
  evaluation: (id: number) => request<Evaluation>(`/api/evaluations/${id}`),
  generateEvaluation: (id: number) => request<Evaluation>(`/api/evaluations/${id}/generate`, { method: 'POST', body: '{}' }),
  saveEvaluation: (id: number, body: Pick<Evaluation, 'criterion_scores' | 'strengths' | 'improvement_areas' | 'summary'>) => request<Evaluation>(`/api/evaluations/${id}`, { method: 'PUT', body: JSON.stringify(body) }),
  candidateInterview: (id: number, token: string) => request<CandidateInterviewState>(`/candidate-api/interviews/${id}`, { headers: { Authorization: `Bearer ${token}` } }),
  prepareInterviewPlan: (id: number) => request<{ interview_id: number; interview_plan: NonNullable<Interview['interview_plan']>; current_stage: string }>(`/api/interviews/${id}/prepare`, { method: 'POST', body: '{}' }),
  startCandidateInterview: (id: number, token: string) => request<{ id: number; status: string; started_at: string; total_question_count: number }>(`/candidate-api/interviews/${id}/start`, { method: 'POST', headers: { Authorization: `Bearer ${token}` }, body: '{}' }),
  submitCandidateResponse: (id: number, token: string, message: string, client_turn_id: string, voice_receipt?: string | null) => request<{ sequence_number: number; idempotent?: boolean; next_question_pending: boolean }>(`/candidate-api/interviews/${id}/responses`, { method: 'POST', headers: { Authorization: `Bearer ${token}` }, body: JSON.stringify({ message, client_turn_id, ...(voice_receipt ? { voice_receipt } : {}) }) }),
  candidateVoiceConfig: (id: number, token: string) => request<CandidateVoiceConfig>(`/candidate-api/interviews/${id}/voice-config`, { headers: { Authorization: `Bearer ${token}` } }),
  transcribeCandidateAudio: (id: number, token: string, audio: Blob, language: string) => {
    const form = new FormData()
    const extension = audio.type.includes('ogg') ? 'ogg' : audio.type.includes('mp4') ? 'm4a' : audio.type.includes('wav') ? 'wav' : 'webm'
    form.append('audio', audio, `candidate-response.${extension}`)
    form.append('language', language)
    return request<CandidateTranscription>(`/candidate-api/interviews/${id}/transcription`, { method: 'POST', headers: { Authorization: `Bearer ${token}` }, body: form })
  },
  candidateQuestionAudio: async (id: number, token: string, sequence: number): Promise<Blob> => {
    const response = await fetch(`${API_BASE}/candidate-api/interviews/${id}/questions/${sequence}/audio`, {
      method: 'POST', credentials: 'include', headers: { Authorization: `Bearer ${token}` }, body: '{}',
    })
    if (!response.ok) {
      const body = await response.json().catch(() => ({})) as ApiEnvelope<unknown>
      throw new ApiError(body.error?.message ?? 'Question audio is unavailable. You can read the question and continue.', response.status)
    }
    if (!response.headers.get('Content-Type')?.startsWith('audio/')) throw new ApiError('The speech provider returned an invalid audio response.', response.status)
    return response.blob()
  },
  generateNextQuestion: (id: number, token: string) => request<{ completed: boolean; sequence_number: number; progress: number }>(`/candidate-api/interviews/${id}/next-question`, { method: 'POST', headers: { Authorization: `Bearer ${token}` }, body: '{}' }),
  completeCandidateInterview: (id: number, token: string) => request<{ id: number; status: string }>(`/candidate-api/interviews/${id}/complete`, { method: 'POST', headers: { Authorization: `Bearer ${token}` }, body: '{}' }),
}
