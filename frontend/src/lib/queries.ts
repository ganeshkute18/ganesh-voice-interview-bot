import { useQuery } from '@tanstack/react-query'
import { api } from './api'

export const keys = {
  me: ['me'] as const,
  jobs: ['jobs'] as const,
  candidates: ['candidates'] as const,
  candidate: (id: number) => ['candidate', id] as const,
  candidateSearch: (filters: object) => ['candidates', filters] as const,
  interviews: ['interviews'] as const,
  interview: (id: number) => ['interview', id] as const,
  evaluations: ['evaluations'] as const,
  aiStatus: ['ai-status'] as const,
}

export function useJobs() {
  return useQuery({ queryKey: keys.jobs, queryFn: api.jobs })
}
export function useCandidates(filters: { q?: string; job_id?: number; status?: string } = {}) {
  return useQuery({ queryKey: keys.candidateSearch(filters), queryFn: () => api.candidates(filters) })
}
export function useCandidate(id: number) {
  return useQuery({ queryKey: keys.candidate(id), queryFn: () => api.candidate(id), enabled: Number.isFinite(id) })
}
export function useInterviews() {
  return useQuery({ queryKey: keys.interviews, queryFn: api.interviews })
}
export function useInterview(id: number) {
  return useQuery({ queryKey: keys.interview(id), queryFn: () => api.interview(id), enabled: Number.isFinite(id) })
}
export function useEvaluations() {
  return useQuery({ queryKey: keys.evaluations, queryFn: api.evaluations })
}
export function useAIStatus() {
  return useQuery({ queryKey: keys.aiStatus, queryFn: api.aiStatus, retry: false, staleTime: 60_000 })
}
