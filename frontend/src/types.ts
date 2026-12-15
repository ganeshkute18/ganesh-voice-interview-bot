export interface ApiEnvelope<T> {
  ok: boolean
  data?: T
  error?: { message: string }
}

export interface Recruiter {
  id: number
  name: string
  email: string
  role: string
}

export type JobStatus = 'draft' | 'active' | 'closed'
export interface Job {
  id: number
  recruiter_id: number
  title: string
  department: string | null
  description: string
  required_skills: string[]
  preferred_skills: string[]
  experience_required: string | null
  interview_duration: number
  status: JobStatus
  created_at: string
}

export type ApplicationStatus = 'new' | 'reviewing' | 'interview' | 'shortlisted' | 'rejected' | 'hired'
export interface CandidateApplication {
  id: number
  job_id: number
  application_status: ApplicationStatus
}

export interface Candidate {
  id: number
  name: string
  email: string | null
  phone: string | null
  experience: string | null
  education: string[]
  skills: string[]
  recruiter_notes?: string
  resume_text?: string | null
  created_at: string
  applications: CandidateApplication[]
}

export type InterviewStatus = 'invited' | 'scheduled' | 'in_progress' | 'completed' | 'cancelled' | 'expired'
export interface InterviewTurn {
  sequence_number: number
  speaker: 'interviewer' | 'candidate' | 'system'
  message: string
  timestamp: string | null
  turn_metadata?: { kind?: string; competency_id?: string | null; objective?: string | null } | null
}

export interface PlannedCompetency {
  id: string
  name: string
  description: string
  category: string
  minutes: number
  question_objective: string
  resume_areas: string[]
}

export interface InterviewPlan {
  objective: string
  role_summary: string
  competencies: PlannedCompetency[]
  allocated_minutes: number
}

export interface Interview {
  id: number
  candidate_id: number
  job_id: number
  application_id: number
  status: InterviewStatus
  scheduled_at: string | null
  started_at: string | null
  completed_at: string | null
  created_at: string
  invitation_expires_at: string
  invitation_revoked?: boolean
  invitation_use_count?: number
  turns?: InterviewTurn[]
  interview_plan?: InterviewPlan | null
  current_stage?: string
  current_competency?: string | null
  current_objective?: string | null
  primary_question_count?: number
  current_followup_count?: number
  total_question_count?: number
  covered_competencies?: string[]
  progress?: number
  ai_metadata?: Record<string, unknown>
}

export interface InvitationCreated extends Interview {
  invitation_token: string
  invitation_path: string
}

export interface Evaluation {
  id: number
  interview_id: number
  criterion_scores: Record<string, number | string | Record<string, unknown>>
  strengths: string[]
  improvement_areas: string[]
  summary: string
  created_at: string
  ai_draft?: boolean
  missing_evidence?: boolean
}

export interface AIProviderStatus {
  provider: string
  zero_cost_mode: boolean
  fallback_enabled: boolean
  live_probe_performed: boolean
  providers: Record<string, { configured: boolean; model: string; free_tier_confirmed: boolean; ready: boolean; health?: string }>
}

export interface CandidateInterviewState {
  id: number
  status: InterviewStatus
  scheduled_at: string | null
  started_at: string | null
  completed_at: string | null
  candidate_name: string
  job: { title: string; description: string; interview_duration: number }
  turns: InterviewTurn[]
  progress: number
  covered_competencies: string[]
  total_competencies: number
  total_question_count: number
  max_questions: number
  current_stage: string
  awaiting_next_question: boolean
  privacy?: {
    raw_audio_retained: false
    text_answers_processed_by: string
    voice_audio_processed_by: string
  }
}

export interface CandidateVoiceConfig {
  recording_enabled: boolean
  speech_playback_enabled: boolean
  supported_languages: string[]
  default_language: string
  max_audio_bytes: number
  max_audio_seconds: number
  supported_audio_types: string[]
  raw_audio_retained: false
}

export interface CandidateTranscription {
  transcript: string
  language: string
  duration_seconds: number
  voice_receipt: string
}

export interface RecruiterDashboard {
  metrics: {
    active_jobs: number
    total_jobs: number
    candidates: number
    total_interviews: number
    completed_interviews: number
    awaiting_review: number
    upcoming_scheduled_interviews: number
  }
  pipeline: Record<string, number>
  recent_activity: Array<{ type: 'candidate' | 'interview'; id: number; title: string; status: string; created_at: string | null }>
}

export interface CandidateComparison {
  job: { id: number; title: string }
  candidates: Array<{
    candidate: Candidate
    application_status: string
    interview: { id: number; status: string; started_at: string | null; completed_at: string | null; progress: number } | null
    evaluation: Evaluation | null
  }>
}
