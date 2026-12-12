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
}
