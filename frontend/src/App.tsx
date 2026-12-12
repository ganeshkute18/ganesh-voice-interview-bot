import { lazy, Suspense } from 'react'
import { Navigate, Route, Routes, useLocation } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import { api, ApiError } from './lib/api'
import { keys } from './lib/queries'
import { LoadingState } from './components/ui'
import { AppShell } from './components/AppShell'
import { AuthPage } from './pages/AuthPage'

const OverviewPage = lazy(() => import('./pages/OverviewPage').then((module) => ({ default: module.OverviewPage })))
const JobsPage = lazy(() => import('./pages/JobsPage').then((module) => ({ default: module.JobsPage })))
const JobDetailPage = lazy(() => import('./pages/JobsPage').then((module) => ({ default: module.JobDetailPage })))
const CandidatesPage = lazy(() => import('./pages/CandidatesPage').then((module) => ({ default: module.CandidatesPage })))
const CandidateDetailPage = lazy(() => import('./pages/CandidatesPage').then((module) => ({ default: module.CandidateDetailPage })))
const InterviewsPage = lazy(() => import('./pages/InterviewsPage').then((module) => ({ default: module.InterviewsPage })))
const InterviewPage = lazy(() => import('./pages/InterviewsPage').then((module) => ({ default: module.InterviewPage })))
const EvaluationsPage = lazy(() => import('./pages/EvaluationsPage').then((module) => ({ default: module.EvaluationsPage })))
const ComparePage = lazy(() => import('./pages/WorkspacePages').then((module) => ({ default: module.ComparePage })))
const ReportsPage = lazy(() => import('./pages/WorkspacePages').then((module) => ({ default: module.ReportsPage })))
const SettingsPage = lazy(() => import('./pages/WorkspacePages').then((module) => ({ default: module.SettingsPage })))
const CandidateInterviewPage = lazy(() => import('./pages/CandidateInterviewPage').then((module) => ({ default: module.CandidateInterviewPage })))

function ProtectedWorkspace() {
  const location = useLocation()
  const session = useQuery({ queryKey: keys.me, queryFn: api.me, retry: false })
  if (session.isPending) return <div className="auth-loading"><LoadingState label="Opening recruiter workspace" /></div>
  if (session.error instanceof ApiError && session.error.status === 401) {
    return <Navigate to="/login" replace state={{ from: location.pathname }} />
  }
  if (session.error) return <div className="auth-loading"><div className="notice notice-error">{session.error.message}</div></div>
  return <AppShell user={session.data!} />
}

export default function App() {
  return <Suspense fallback={<div className="auth-loading"><LoadingState label="Loading workspace"/></div>}><Routes>
    <Route path="/login" element={<AuthPage mode="login" />} />
    <Route path="/register" element={<AuthPage mode="register" />} />
    <Route path="/candidate/interviews/:interviewId" element={<CandidateInterviewPage />} />
    <Route element={<ProtectedWorkspace />}>
      <Route index element={<OverviewPage />} />
      <Route path="jobs" element={<JobsPage />} />
      <Route path="jobs/:jobId" element={<JobDetailPage />} />
      <Route path="candidates" element={<CandidatesPage />} />
      <Route path="candidates/:candidateId" element={<CandidateDetailPage />} />
      <Route path="interviews" element={<InterviewsPage />} />
      <Route path="interviews/:interviewId" element={<InterviewPage />} />
      <Route path="evaluations" element={<EvaluationsPage />} />
      <Route path="compare" element={<ComparePage />} />
      <Route path="reports" element={<ReportsPage />} />
      <Route path="settings" element={<SettingsPage />} />
    </Route>
    <Route path="*" element={<Navigate to="/" replace />} />
  </Routes></Suspense>
}
