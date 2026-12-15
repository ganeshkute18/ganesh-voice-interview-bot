import { useEffect, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Bar, BarChart, CartesianGrid, Cell, Pie, PieChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Download, GitCompareArrows, Moon, ShieldCheck, Sun } from 'lucide-react'
import { Button, EmptyState, PageHeader, Panel } from '../components/ui'
import { useCandidates, useInterviews, useJobs } from '../lib/queries'
import { api } from '../lib/api'
import { keys } from '../lib/queries'
import type { InterviewStatus, Recruiter } from '../types'

export function ComparePage() {
  const candidates = useCandidates()
  const jobs = useJobs()
  const [selected, setSelected] = useState<number[]>([])
  const [jobId, setJobId] = useState('')
  const comparison = useQuery({
    queryKey: ['comparison', jobId, selected],
    queryFn: () => api.compareCandidates(Number(jobId), selected),
    enabled: Boolean(jobId) && selected.length >= 2,
  })
  const candidateRows = candidates.data ?? []
  const eligibleCandidates = jobId ? candidateRows.filter((candidate) => candidate.applications.some((application) => application.job_id === Number(jobId))) : candidateRows
  const chosen = comparison.data?.candidates.map((item) => item.candidate) ?? []
  const comparisonByCandidate = new Map(comparison.data?.candidates.map((item) => [item.candidate.id, item]) ?? [])
  function toggle(id: number) {
    setSelected((current) => current.includes(id) ? current.filter((item) => item !== id) : current.length < 3 ? [...current, id] : current)
  }
  return <><PageHeader eyebrow="Structured review" title="Candidate comparison" description="Review up to three candidate profiles side by side. The workspace does not rank candidates or generate hiring recommendations."/>
    <Panel title="Choose job and candidates" description="Comparisons are limited to candidates applying to the same owned job.">
      <label className="field" style={{ margin: '0 17px 12px' }}><span>Job</span><select value={jobId} onChange={(event) => { setJobId(event.target.value); setSelected([]) }}><option value="">Choose a job…</option>{jobs.data?.map((job) => <option key={job.id} value={job.id}>{job.title}</option>)}</select></label>
      {jobId ? <div className="compare-picker">{eligibleCandidates.length ? eligibleCandidates.map((candidate) => <label className={`compare-option ${selected.includes(candidate.id) ? 'compare-option-selected' : ''}`} key={candidate.id}><input type="checkbox" checked={selected.includes(candidate.id)} disabled={!selected.includes(candidate.id) && selected.length >= 3} onChange={() => toggle(candidate.id)}/><span className="candidate-avatar">{candidate.name.slice(0,1).toUpperCase()}</span><span className="compare-option-copy"><strong>{candidate.name}</strong><small>{candidate.email || 'Candidate profile'}</small></span></label>) : <EmptyState title="No candidates for this job" description="Associate candidates with this job before comparing them."/>}</div> : <div className="compare-limit">Choose a job to see eligible candidates.</div>}
      {eligibleCandidates.length ? <div className="compare-limit">{selected.length} of 3 selected</div> : null}
    </Panel>
    {comparison.isError ? <Panel><div className="notice notice-error">{comparison.error.message}</div></Panel> : chosen.length ? <Panel className="compare-table-panel" title={comparison.data?.job.title ?? 'Candidate comparison'} description="Consistent evidence and evaluation status only; no aggregate ranking is generated."><div className="compare-grid" style={{ gridTemplateColumns: `150px repeat(${chosen.length}, minmax(190px, 1fr))` }}><div className="compare-label-column"><span className="compare-heading-spacer"/><CompareLabel label="Experience"/><CompareLabel label="Skills"/><CompareLabel label="Application"/><CompareLabel label="Interview"/><CompareLabel label="Evaluation evidence"/><CompareLabel label="Recruiter notes"/></div>{chosen.map((candidate) => { const item = comparisonByCandidate.get(candidate.id)!; return <div className="compare-column" key={candidate.id}><div className="compare-person"><div className="candidate-avatar candidate-avatar-large">{candidate.name.slice(0,1).toUpperCase()}</div><strong>{candidate.name}</strong><small>{candidate.email || 'No email address'}</small></div><CompareValue>{candidate.experience || 'Not specified'}</CompareValue><CompareValue><div className="skill-chips">{candidate.skills.length ? candidate.skills.map((skill) => <span key={skill} className="skill-chip">{skill}</span>) : <span className="muted-cell">No skills listed</span>}</div></CompareValue><CompareValue>{item.application_status}</CompareValue><CompareValue>{item.interview ? `${item.interview.status} · ${item.interview.progress}%` : 'No interview'}</CompareValue>    <CompareValue>{item.evaluation ? <div>{item.evaluation.ai_draft ? 'AI draft - recruiter review required' : 'Recruiter-reviewed'}<br/>Criteria: {Object.keys(item.evaluation.criterion_scores).length}<br/>Missing evidence: {item.evaluation.missing_evidence ? 'Explicitly noted' : 'No flag'}</div> : 'Evaluation not available'}</CompareValue><CompareValue>{candidate.recruiter_notes || 'No recruiter notes'}</CompareValue></div> })}</div></Panel> : <Panel><EmptyState icon={<GitCompareArrows size={18}/>} title="Select profiles to compare" description="Choose a job and at least two candidate records above."/></Panel>}
  </>
}

interface CompareLabelProps { readonly label: string }
function CompareLabel({ label }: CompareLabelProps) { return <div className="compare-label">{label}</div> }
interface CompareValueProps { readonly children: React.ReactNode }
function CompareValue({ children }: CompareValueProps) { return <div className="compare-value">{children}</div> }

const statusColors: Record<InterviewStatus, string> = {
  invited: '#8299ff', scheduled: '#9b8afb', in_progress: '#f0a34b', completed: '#31a47c', cancelled: '#98a2b3', expired: '#dc7470',
}

export function ReportsPage() {
  const jobs = useJobs()
  const candidates = useCandidates()
  const interviews = useInterviews()
  const jobRows = jobs.data ?? []
  const candidateRows = candidates.data ?? []
  const interviewRows = interviews.data ?? []
  const interviewData = Object.entries(statusColors).map(([status, fill]) => ({ status: status.replace('_', ' '), count: interviewRows.filter((item) => item.status === status).length, fill }))
  const jobData = ['active', 'draft', 'closed'].map((status) => ({ status, jobs: jobRows.filter((job) => job.status === status).length }))
  const appData = ['new', 'reviewing', 'interview', 'shortlisted', 'rejected', 'hired'].map((status) => ({ status, candidates: candidateRows.filter((candidate) => candidate.applications.some((application) => application.application_status === status)).length }))
  const hasData = Boolean(jobRows.length || candidateRows.length || interviewRows.length)

  async function exportCsv() {
    const blob = await api.workspaceReportCsv()
    const url = URL.createObjectURL(blob)
    const anchor = document.createElement('a')
    anchor.href = url
    anchor.download = 'northstar-recruiting-report.csv'
    anchor.click()
    URL.revokeObjectURL(url)
  }

  return <><PageHeader eyebrow="Workspace insights" title="Reports" description="A view of the records your team has created. Counts reflect stored jobs, applications, and interviews." actions={<Button variant="secondary" icon={<Download size={15}/>} onClick={exportCsv} disabled={!hasData}>Export CSV</Button>}/>
    {!hasData ? <Panel><EmptyState title="Reports will grow with your workspace" description="Once you have jobs, candidates, or interviews, this page will summarize those records. No sample or projected data is included."/></Panel> : <>
      <div className="report-summary"><Summary label="Jobs" value={jobRows.length}/><Summary label="Candidates" value={candidateRows.length}/><Summary label="Applications" value={candidateRows.reduce((total, candidate) => total + candidate.applications.length, 0)}/><Summary label="Interviews" value={interviewRows.length}/></div>
      <div className="report-grid"><Panel title="Interview status" description="Current state of interview records."><div className="report-chart"><ResponsiveContainer width="100%" height="100%"><PieChart><Pie data={interviewData.filter((entry) => entry.count > 0)} dataKey="count" nameKey="status" innerRadius={58} outerRadius={88} paddingAngle={3}>{interviewData.filter((entry) => entry.count > 0).map((entry) => <Cell key={entry.status} fill={entry.fill}/>)}</Pie><Tooltip contentStyle={{ background: 'var(--surface)', border: '1px solid var(--line)', borderRadius: 8, fontSize: 11 }}/></PieChart></ResponsiveContainer><div className="chart-legend">{interviewData.map((item) => <span key={item.status}><i style={{ backgroundColor: item.fill }}/>{item.status}<strong>{item.count}</strong></span>)}</div></div></Panel><Panel title="Roles by status" description="Jobs in your recruiter account."><div className="report-chart report-chart-short"><ResponsiveContainer width="100%" height="100%"><BarChart data={jobData} margin={{ left: -22, right: 10, top: 8, bottom: 0 }}><CartesianGrid stroke="var(--line)" strokeDasharray="3 4" vertical={false}/><XAxis dataKey="status" tickLine={false} axisLine={false} tick={{ fill: 'var(--muted)', fontSize: 10 }}/><YAxis allowDecimals={false} tickLine={false} axisLine={false} tick={{ fill: 'var(--muted)', fontSize: 10 }}/><Tooltip contentStyle={{ background: 'var(--surface)', border: '1px solid var(--line)', borderRadius: 8, fontSize: 11 }}/><Bar dataKey="jobs" fill="#4263eb" radius={[4,4,0,0]} maxBarSize={42}/></BarChart></ResponsiveContainer></div></Panel><Panel title="Candidate application stages" description="Candidates with an application at each stage."><div className="stage-bars">{appData.map((entry) => <div className="stage-row" key={entry.status}><span>{entry.status}</span><div className="stage-track"><span style={{ width: `${Math.max(0, candidateRows.length ? (entry.candidates / candidateRows.length) * 100 : 0)}%` }}/></div><strong>{entry.candidates}</strong></div>)}</div></Panel></div>
    </>}
  </>
}

interface SummaryProps { readonly label: string; readonly value: number }
function Summary({ label, value }: SummaryProps) { return <section className="report-summary-card"><span>{label}</span><strong>{value.toLocaleString()}</strong></section> }

export function SettingsPage() {
  const [dark, setDark] = useState(() => localStorage.getItem('northstar-theme') === 'dark')
  useEffect(() => { document.documentElement.dataset.theme = dark ? 'dark' : 'light' }, [dark])
  function updateTheme() {
    const next = !dark
    setDark(next)
    localStorage.setItem('northstar-theme', next ? 'dark' : 'light')
    document.documentElement.dataset.theme = next ? 'dark' : 'light'
  }
  return <><PageHeader eyebrow="Workspace preferences" title="Settings" description="Manage how the recruiter workspace looks and review account access details."/>
    <div className="settings-grid"><Panel title="Appearance" description="Choose a comfortable display theme for this browser."><div className="setting-row"><div className="setting-icon">{dark ? <Sun size={17}/> : <Moon size={17}/>}</div><div className="setting-copy"><strong>{dark ? 'Dark theme' : 'Light theme'}</strong><span>Your preference is stored in this browser.</span></div><Button variant="secondary" size="sm" onClick={updateTheme}>{dark ? 'Use light' : 'Use dark'}</Button></div></Panel>
      <Panel title="Recruiter account" description="Your secure sign-in profile."><AccountInfo/><div className="notice"><ShieldCheck size={15}/> Recruiter API writes use CSRF-protected session cookies. Candidate records and resumes are scoped to your account.</div></Panel>
      <Panel title="Data and privacy"><p className="muted-copy">Candidate profiles, uploaded resumes, interview conversations, and recruiter-written evaluations are stored by the existing Flask service. Resume downloads remain private and require an authenticated owner session.</p></Panel>
    </div>
  </>
}

function AccountInfo() {
  const user = useQuery({ queryKey: keys.me, queryFn: api.me })
  if (user.isPending) return <div className="muted-copy">Loading account details…</div>
  if (user.error) return <div className="notice notice-error">{user.error.message}</div>
  return <AccountDetails user={user.data!}/>
}

interface AccountDetailsProps { readonly user: Recruiter }
function AccountDetails({ user }: AccountDetailsProps) {
  return <div className="settings-account"><div className="setting-row"><div><strong>Account name</strong><span>{user.name}</span></div></div><div className="setting-row"><div><strong>Email</strong><span>{user.email}</span></div></div><div className="setting-row"><div><strong>Role</strong><span>{user.role}</span></div></div></div>
}
