import { useMemo } from 'react'
import { Link } from 'react-router-dom'
import { ArrowRight, BriefcaseBusiness, CircleCheck, Plus, UsersRound, Video } from 'lucide-react'
import { Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { useCandidates, useEvaluations, useInterviews, useJobs } from '../lib/queries'
import { Badge, Button, EmptyState, LoadingState, PageHeader, Panel } from '../components/ui'
import type { Candidate, Interview } from '../types'

function monthLabel(date: Date) { return date.toLocaleDateString(undefined, { month: 'short' }) }

export function OverviewPage() {
  const jobs = useJobs()
  const candidates = useCandidates()
  const interviews = useInterviews()
  const evaluations = useEvaluations()
  const loading = jobs.isPending || candidates.isPending || interviews.isPending || evaluations.isPending
  const records = useMemo(() => {
    const now = new Date()
    const monthBins = Array.from({ length: 6 }, (_, index) => {
      const month = new Date(now.getFullYear(), now.getMonth() - 5 + index, 1)
      return { key: `${month.getFullYear()}-${month.getMonth()}`, month: monthLabel(month), candidates: 0, interviews: 0 }
    })
    const add = (date: string, key: 'candidates' | 'interviews') => {
      const parsed = new Date(date)
      const entry = monthBins.find((bin) => bin.key === `${parsed.getFullYear()}-${parsed.getMonth()}`)
      if (entry) entry[key] += 1
    }
    candidates.data?.forEach((candidate) => add(candidate.created_at, 'candidates'))
    interviews.data?.forEach((interview) => add(interview.created_at, 'interviews'))
    return monthBins.map(({ month, candidates: candidateCount, interviews: interviewCount }) => ({ month, candidates: candidateCount, interviews: interviewCount }))
  }, [candidates.data, interviews.data])
  const jobRows = jobs.data ?? []
  const candidateRows = candidates.data ?? []
  const interviewRows = interviews.data ?? []
  const activeJobs = jobRows.filter((job) => job.status === 'active').length
  const inProgress = interviewRows.filter((interview) => interview.status === 'in_progress').length
  const completed = interviewRows.filter((interview) => interview.status === 'completed').length
  const awaitingReview = Math.max(0, completed - (evaluations.data?.length ?? 0))
  const latestCandidates = [...candidateRows].sort((a, b) => b.created_at.localeCompare(a.created_at)).slice(0, 5)
  const jobMap = new Map(jobRows.map((job) => [job.id, job.title]))
  const interviewsByCandidate = new Map(interviewRows.map((interview) => [interview.candidate_id, interview]))

  if (loading) return <LoadingState />
  const error = jobs.error || candidates.error || interviews.error || evaluations.error
  if (error) return <div className="notice notice-error">{error.message}</div>

  return <>
    <PageHeader eyebrow="Workspace overview" title="Good work starts with a clear view." description="Keep an eye on your open roles, candidate pipeline, and interviews in progress." actions={<><Link to="/candidates"><Button variant="secondary" icon={<UsersRound size={15} />}>Add candidate</Button></Link><Link to="/jobs"><Button variant="primary" icon={<Plus size={16} />}>Create a job</Button></Link></>} />
    <div className="metric-grid">
      <MetricCard label="Active jobs" value={activeJobs} helper={`${jobRows.length} total roles`} icon={<BriefcaseBusiness size={17} />} tone="blue" />
      <MetricCard label="Candidates" value={candidateRows.length} helper="Across your workspace" icon={<UsersRound size={17} />} tone="purple" />
      <MetricCard label="Interviews in progress" value={inProgress} helper={`${interviewRows.filter((interview) => interview.status === 'invited' || interview.status === 'scheduled').length} invitations outstanding`} icon={<Video size={17} />} tone="amber" />
      <MetricCard label="Awaiting evaluation" value={awaitingReview} helper={`${completed} completed interviews`} icon={<CircleCheck size={17} />} tone="green" />
    </div>
    <div className="overview-grid">
      <Panel title="Hiring activity" description="Candidate and interview records created in the last six months.">
        {candidateRows.length || interviewRows.length ? <div className="chart-area"><ResponsiveContainer width="100%" height="100%"><AreaChart data={records} margin={{ top: 8, right: 10, bottom: 0, left: -20 }}>
          <defs><linearGradient id="candidate-fill" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor="#4263eb" stopOpacity={.18}/><stop offset="95%" stopColor="#4263eb" stopOpacity={0}/></linearGradient></defs>
          <CartesianGrid stroke="var(--line)" strokeDasharray="3 4" vertical={false}/><XAxis dataKey="month" tickLine={false} axisLine={false} tick={{ fill: 'var(--muted)', fontSize: 10 }}/><YAxis allowDecimals={false} tickLine={false} axisLine={false} tick={{ fill: 'var(--muted)', fontSize: 10 }}/><Tooltip contentStyle={{ background: 'var(--surface)', border: '1px solid var(--line)', borderRadius: 8, fontSize: 11 }}/>
          <Area type="monotone" dataKey="candidates" name="Candidates" stroke="#4263eb" fill="url(#candidate-fill)" strokeWidth={2}/><Area type="monotone" dataKey="interviews" name="Interviews" stroke="#31a47c" fill="transparent" strokeWidth={2}/>
        </AreaChart></ResponsiveContainer></div> : <EmptyState title="Activity will appear here" description="As your team adds candidates and schedules interviews, your hiring activity will take shape."/>}
      </Panel>
      <Panel title="Interview pipeline" description="Current status across your interview invitations.">
        {interviewRows.length ? <PipelineSummary interviews={interviewRows}/> : <EmptyState title="No interviews yet" description="Create a role, add an application, and send your first interview invitation." action={<Link to="/jobs"><Button size="sm" variant="secondary">View jobs</Button></Link>}/ >}
      </Panel>
    </div>
    <div className="overview-grid overview-bottom">
      <Panel title="Recently added candidates" description="The latest candidate records in your workspace." action={<Link className="panel-action" to="/candidates">View all <ArrowRight size={14}/></Link>}>
        {latestCandidates.length ? <div className="recent-list">{latestCandidates.map((candidate) => <RecentCandidate key={candidate.id} candidate={candidate} interview={interviewsByCandidate.get(candidate.id)} jobMap={jobMap}/>)}</div> : <EmptyState title="Your candidate list is ready" description="Add a candidate profile or upload a resume to get started." action={<Link to="/candidates"><Button size="sm" variant="secondary">Browse candidates</Button></Link>}/>}
      </Panel>
      <Panel title="Open roles" description="Roles currently accepting candidates." action={<Link className="panel-action" to="/jobs">Manage jobs <ArrowRight size={14}/></Link>}>
        {jobRows.filter((job) => job.status === 'active').length ? <div className="open-jobs-list">{jobRows.filter((job) => job.status === 'active').slice(0, 5).map((job) => <Link className="open-job-row" to={`/jobs/${job.id}`} key={job.id}><div className="job-icon"><BriefcaseBusiness size={16}/></div><div className="open-job-copy"><strong>{job.title}</strong><span>{job.department || 'General'} · {candidateRows.filter((candidate) => candidate.applications.some((application) => application.job_id === job.id)).length} candidates</span></div><ArrowRight size={15}/></Link>)}</div> : <EmptyState title="No active roles" description="Activate a draft role when it is ready to receive candidate applications." action={<Link to="/jobs"><Button size="sm" variant="secondary">View jobs</Button></Link>}/>}
      </Panel>
    </div>
  </>
}

interface MetricCardProps { readonly label: string; readonly value: number; readonly helper: string; readonly icon: React.ReactNode; readonly tone: string }
function MetricCard({ label, value, helper, icon, tone }: MetricCardProps) {
  return <section className="metric-card"><div className={`metric-icon metric-${tone}`}>{icon}</div><div className="metric-label">{label}</div><div className="metric-value">{value.toLocaleString()}</div><div className="metric-helper">{helper}</div></section>
}

interface PipelineSummaryProps { readonly interviews: Interview[] }
function PipelineSummary({ interviews }: PipelineSummaryProps) {
  const labels = [{ status: 'invited', label: 'Invited', color: '#8299ff' }, { status: 'scheduled', label: 'Scheduled', color: '#9b8afb' }, { status: 'in_progress', label: 'In progress', color: '#f0a34b' }, { status: 'completed', label: 'Completed', color: '#31a47c' }, { status: 'cancelled', label: 'Cancelled', color: '#98a2b3' }, { status: 'expired', label: 'Expired', color: '#dc7470' }]
  return <div className="pipeline-summary"><div className="pipeline-total"><strong>{interviews.length}</strong><span>Total interviews</span></div><div className="pipeline-bars">{labels.map((item) => {
    const count = interviews.filter((interview) => interview.status === item.status).length
    return <div className="pipeline-row" key={item.status}><span className="pipeline-color" style={{ backgroundColor: item.color }}/><span className="pipeline-label">{item.label}</span><div className="pipeline-track"><span style={{ width: `${interviews.length ? (count / interviews.length) * 100 : 0}%`, backgroundColor: item.color }}/></div><span className="pipeline-count">{count}</span></div>
  })}</div></div>
}

interface RecentCandidateProps { readonly candidate: Candidate; readonly interview?: Interview; readonly jobMap: Map<number, string> }
function RecentCandidate({ candidate, interview, jobMap }: RecentCandidateProps) {
  return <Link className="recent-candidate" to={`/candidates/${candidate.id}`}><div className="candidate-avatar">{candidate.name.slice(0, 1).toUpperCase()}</div><div className="recent-candidate-copy"><strong>{candidate.name}</strong><span>{candidate.applications[0] ? jobMap.get(candidate.applications[0].job_id) ?? 'Application' : candidate.email || 'Candidate profile'}</span></div><Badge tone={interview?.status === 'completed' ? 'green' : interview?.status === 'in_progress' ? 'amber' : 'neutral'}>{interview?.status ? interview.status.replace('_', ' ') : 'New'}</Badge></Link>
}
