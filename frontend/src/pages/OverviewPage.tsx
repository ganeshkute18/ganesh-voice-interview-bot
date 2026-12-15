import { useQuery } from '@tanstack/react-query'
import { Link } from 'react-router-dom'
import { ArrowRight, BriefcaseBusiness, CircleCheck, Clock3, Plus, UsersRound, Video } from 'lucide-react'
import { api } from '../lib/api'
import { Badge, Button, EmptyState, LoadingState, PageHeader, Panel } from '../components/ui'
import { useJobs } from '../lib/queries'

export function OverviewPage() {
  const dashboard = useQuery({ queryKey: ['dashboard'], queryFn: api.dashboard, retry: 1 })
  const jobs = useJobs()
  if (dashboard.isPending || jobs.isPending) return <LoadingState />
  if (dashboard.error) return <div className="notice notice-error">{dashboard.error.message}</div>
  if (jobs.error) return <div className="notice notice-error">{jobs.error.message}</div>
  const data = dashboard.data!
  const metrics = data.metrics
  const activeJobs = jobs.data?.filter((job) => job.status === 'active') ?? []
  const pipelineLabels = [
    ['new', 'New'], ['reviewing', 'Reviewing'], ['interview', 'Interview'],
    ['shortlisted', 'Shortlisted'], ['rejected', 'Rejected'], ['hired', 'Hired'],
  ] as const
  return <>
    <PageHeader eyebrow="Workspace overview" title="Good work starts with a clear view." description="Real-time recruiter activity calculated from your stored records." actions={<><Link to="/candidates"><Button variant="secondary" icon={<UsersRound size={15}/>}>Add candidate</Button></Link><Link to="/jobs"><Button variant="primary" icon={<Plus size={16}/>}>Create a job</Button></Link></>}/>
    <div className="metric-grid">
      <MetricCard label="Active jobs" value={metrics.active_jobs} helper={`${metrics.total_jobs} total roles`} icon={<BriefcaseBusiness size={17}/>} tone="blue"/>
      <MetricCard label="Candidates" value={metrics.candidates} helper="Across your workspace" icon={<UsersRound size={17}/>} tone="purple"/>
      <MetricCard label="Interviews" value={metrics.total_interviews} helper={`${metrics.completed_interviews} completed`} icon={<Video size={17}/>} tone="amber"/>
      <MetricCard label="Awaiting review" value={metrics.awaiting_review} helper="Completed interviews without evaluation" icon={<CircleCheck size={17}/>} tone="green"/>
      <MetricCard label="Upcoming" value={metrics.upcoming_scheduled_interviews} helper="Scheduled invitations" icon={<Clock3 size={17}/>} tone="blue"/>
    </div>
    <div className="overview-grid">
      <Panel title="Candidate pipeline" description="Applications currently at each stage.">
        {Object.values(data.pipeline).some((count) => count > 0) ? <div className="stage-bars">{pipelineLabels.map(([key, label]) => <div className="stage-row" key={key}><span>{label}</span><div className="stage-track"><span style={{ width: `${Math.max(0, metrics.candidates ? (data.pipeline[key] / metrics.candidates) * 100 : 0)}%` }}/></div><strong>{data.pipeline[key]}</strong></div>)}</div> : <EmptyState title="No applications yet" description="Associated candidates and applications will appear here."/>}
      </Panel>
      <Panel title="Recent recruiter activity" description="The latest candidate records and interviews." action={<Link className="panel-action" to="/interviews">View interviews <ArrowRight size={14}/></Link>}>
        {data.recent_activity.length ? <div className="recent-list">{data.recent_activity.map((item) => <div className="recent-candidate" key={`${item.type}-${item.id}`}><div className="candidate-avatar">{item.title.slice(0, 1).toUpperCase()}</div><div className="recent-candidate-copy"><strong>{item.title}</strong><span>{item.type === 'candidate' ? 'Candidate profile added' : 'Interview activity'}</span></div><Badge tone={item.status === 'completed' ? 'green' : item.status === 'in_progress' ? 'amber' : 'neutral'}>{item.status.replace('_', ' ')}</Badge></div>)}</div> : <EmptyState title="No recent activity" description="Create a job or candidate to begin."/>}
      </Panel>
    </div>
    <div className="overview-grid overview-bottom">
      <Panel title="Open roles" description="Roles currently accepting candidates." action={<Link className="panel-action" to="/jobs">Manage jobs <ArrowRight size={14}/></Link>}>
        {activeJobs.length ? <div className="open-jobs-list">{activeJobs.slice(0, 5).map((job) => <Link className="open-job-row" to={`/jobs/${job.id}`} key={job.id}><div className="job-icon"><BriefcaseBusiness size={16}/></div><div className="open-job-copy"><strong>{job.title}</strong><span>{job.department || 'General'}</span></div><ArrowRight size={15}/></Link>)}</div> : <EmptyState title="No active roles" description="Activate a draft role when it is ready for candidates."/>}
      </Panel>
    </div>
  </>
}

interface MetricCardProps { label: string; value: number; helper: string; icon: React.ReactNode; tone: string }
function MetricCard({ label, value, helper, icon, tone }: MetricCardProps) {
  return <section className="metric-card"><div className={`metric-icon metric-${tone}`}>{icon}</div><div className="metric-label">{label}</div><div className="metric-value">{value.toLocaleString()}</div><div className="metric-helper">{helper}</div></section>
}
