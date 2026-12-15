import { useMutation, useQueryClient } from '@tanstack/react-query'
import { ArrowLeft, CalendarDays, ClipboardList, Download, MessageSquareText, Plus, Search, Sparkles, Video } from 'lucide-react'
import { useMemo, useState } from 'react'
import { useForm } from 'react-hook-form'
import { Link, useParams } from 'react-router-dom'
import { z } from 'zod'
import { zodResolver } from '@hookform/resolvers/zod'
import { Badge, Button, EmptyState, fieldError, LoadingState, Modal, PageHeader, Panel, useToast } from '../components/ui'
import { StatusBadge } from './JobsPage'
import { api } from '../lib/api'
import { keys, useCandidates, useInterview, useInterviews, useJobs } from '../lib/queries'
import type { Candidate, Interview, InterviewStatus } from '../types'

function prettyDate(value: string | null) { return value ? new Intl.DateTimeFormat(undefined, { dateStyle: 'medium', timeStyle: 'short' }).format(new Date(value)) : 'Not scheduled' }

export function InterviewsPage() {
  const interviews = useInterviews()
  const jobs = useJobs()
  const candidates = useCandidates()
  const [query, setQuery] = useState('')
  const [status, setStatus] = useState<'all' | InterviewStatus>('all')
  const candidateMap = useMemo(() => new Map((candidates.data ?? []).map((candidate) => [candidate.id, candidate])), [candidates.data])
  const jobMap = useMemo(() => new Map((jobs.data ?? []).map((job) => [job.id, job.title])), [jobs.data])
  const filtered = (interviews.data ?? []).filter((interview) => {
    const candidateName = candidateMap.get(interview.candidate_id)?.name ?? ''
    const jobName = jobMap.get(interview.job_id) ?? ''
    return (status === 'all' || interview.status === status) && `${candidateName} ${jobName}`.toLowerCase().includes(query.toLowerCase())
  })
  if (interviews.isPending || jobs.isPending || candidates.isPending) return <LoadingState />
  if (interviews.error) return <div className="notice notice-error">{interviews.error.message}</div>
  return <><PageHeader eyebrow="Conversations" title="Interviews" description="Track invitations, scheduled conversations, and completed interviews." actions={<Link to="/candidates"><Button variant="primary" icon={<Plus size={15}/>}>Invite a candidate</Button></Link>}/>
    <div className="toolbar"><label className="search-field"><Search size={16}/><input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search candidate or role" aria-label="Search interviews"/></label><select className="filter-select" value={status} onChange={(event) => setStatus(event.target.value as typeof status)} aria-label="Filter interviews by status"><option value="all">All statuses</option><option value="invited">Invited</option><option value="scheduled">Scheduled</option><option value="in_progress">In progress</option><option value="completed">Completed</option><option value="cancelled">Cancelled</option><option value="expired">Expired</option></select><span className="toolbar-count">{filtered.length} interviews</span></div>
    <Panel className="flush-panel">{filtered.length ? <div className="table-wrap"><table className="data-table"><thead><tr><th>Candidate</th><th>Role</th><th>Status</th><th>Scheduled</th><th>Last updated</th><th/></tr></thead><tbody>{filtered.map((interview) => <InterviewRow key={interview.id} interview={interview} candidate={candidateMap.get(interview.candidate_id)} jobTitle={jobMap.get(interview.job_id)}/>)}</tbody></table></div> : <EmptyState icon={<Video size={18}/>} title={interviews.data?.length ? 'No interviews match those filters' : 'Your interview list is clear'} description={interviews.data?.length ? 'Change the search or choose another status.' : 'Create an application for a candidate, then send an interview invitation from the job page.'} action={!interviews.data?.length ? <Link to="/jobs"><Button size="sm">View jobs</Button></Link> : undefined}/>}</Panel>
  </>
}

interface InterviewRowProps { readonly interview: Interview; readonly candidate?: Candidate; readonly jobTitle?: string }
function InterviewRow({ interview, candidate, jobTitle }: InterviewRowProps) {
  return <tr><td><Link className="table-primary" to={`/interviews/${interview.id}`}>{candidate?.name ?? `Candidate ${interview.candidate_id}`}</Link><span className="table-secondary">{candidate?.email ?? 'Candidate interview'}</span></td><td>{jobTitle ?? `Job ${interview.job_id}`}</td><td><StatusBadge status={interview.status}/></td><td>{prettyDate(interview.scheduled_at)}</td><td className="muted-cell">{prettyDate(interview.completed_at ?? interview.started_at ?? interview.created_at)}</td><td><Link to={`/interviews/${interview.id}`}><Button size="sm" variant="ghost">View interview</Button></Link></td></tr>
}

const turnSchema = z.object({ message: z.string().trim().min(1, 'Write a question or interviewer note.').max(12_000) })
type TurnValues = z.infer<typeof turnSchema>

export function InterviewPage() {
  const id = Number(useParams().interviewId)
  const interview = useInterview(id)
  const candidates = useCandidates()
  const jobs = useJobs()
  const client = useQueryClient()
  const { notify } = useToast()
  const [confirmRevoke, setConfirmRevoke] = useState(false)
  const form = useForm<TurnValues>({ resolver: zodResolver(turnSchema), defaultValues: { message: '' } })
  const addTurn = useMutation({ mutationFn: (values: TurnValues) => api.addInterviewerTurn(id, values.message), onSuccess: () => { void client.invalidateQueries({ queryKey: keys.interview(id) }); void client.invalidateQueries({ queryKey: keys.interviews }); form.reset(); notify('Interviewer turn saved.') }, onError: (error) => notify(fieldError(error), 'error') })
  const draftQuestion = useMutation({ mutationFn: async () => {
    const record = interview.data!
    const [candidate, job] = await Promise.all([api.candidate(record.candidate_id), api.job(record.job_id)])
    if (!candidate.resume_text) throw new Error('Upload a resume for this candidate before drafting a question.')
    if (!job.required_skills.length) throw new Error('Add at least one required skill to this job before drafting an AI question.')
    return api.askInterviewQuestion(candidate.resume_text, { role: job.title, description: job.description, skills: job.required_skills }, (record.turns ?? []).filter((turn) => turn.speaker === 'candidate').map((turn) => turn.message))
  }, onSuccess: (question) => { form.setValue('message', question, { shouldValidate: true }); notify('Question drafted from the candidate resume and job rubric.', 'info') }, onError: (error) => notify(fieldError(error), 'error') })
  const preparePlan = useMutation({ mutationFn: () => api.prepareInterviewPlan(id), onSuccess: () => { void client.invalidateQueries({ queryKey: keys.interview(id) }); notify('Candidate-specific interview plan prepared.') }, onError: (error) => notify(fieldError(error), 'error') })
  const revoke = useMutation({ mutationFn: () => api.revokeInterview(id), onSuccess: () => { void client.invalidateQueries({ queryKey: keys.interview(id) }); void client.invalidateQueries({ queryKey: keys.interviews }); setConfirmRevoke(false); notify('Invitation revoked.') }, onError: (error) => notify(fieldError(error), 'error') })
  async function downloadReport() {
    try {
      const blob = await api.interviewReportCsv(id)
      const url = URL.createObjectURL(blob)
      const link = document.createElement('a')
      link.href = url
      link.download = `interview-${id}-report.csv`
      link.click()
      URL.revokeObjectURL(url)
      notify('Interview report downloaded.')
    } catch (error) {
      notify(fieldError(error), 'error')
    }
  }
  if (interview.isPending || candidates.isPending || jobs.isPending) return <LoadingState />
  if (interview.error || candidates.error || jobs.error) return <div className="notice notice-error">{interview.error?.message ?? candidates.error?.message ?? jobs.error?.message}</div>
  const info = interview.data!
  const candidate = candidates.data?.find((item) => item.id === info.candidate_id)
  const job = jobs.data?.find((item) => item.id === info.job_id)
  const canAddTurn = !info.interview_plan && ['invited', 'scheduled', 'in_progress'].includes(info.status)
  const canPreparePlan = !info.interview_plan && !info.started_at && ['invited', 'scheduled'].includes(info.status)
  return <><div className="detail-back"><Link to="/interviews"><ArrowLeft size={15}/> All interviews</Link></div>
    <PageHeader eyebrow={job?.title ?? 'Interview'} title={candidate?.name ?? `Candidate ${info.candidate_id}`} description={candidate?.email ?? 'Interview record'} actions={<><StatusBadge status={info.status}/><Button variant="secondary" icon={<Download size={14}/>} onClick={() => void downloadReport()}>Download report</Button>{canPreparePlan ? <Button variant="primary" icon={<Sparkles size={14}/>} disabled={preparePlan.isPending} onClick={() => preparePlan.mutate()}>{preparePlan.isPending ? 'Preparing plan…' : 'Prepare AI interview'}</Button> : null}{info.status !== 'completed' && info.status !== 'cancelled' && info.status !== 'expired' ? <Button variant="danger" onClick={() => setConfirmRevoke(true)}>Revoke invitation</Button> : null}</>}/>
    <div className="detail-grid"><div className="detail-main">{info.interview_plan ? <Panel title="AI interview plan" description={info.interview_plan.objective}><div className="muted-copy mb-3">{info.interview_plan.role_summary}</div><div className="completeness-row"><span>Plan progress</span><strong>{Math.round(info.progress ?? 0)}%</strong></div><div className="ai-plan-progress mt-2 mb-3"><span style={{ width: `${Math.min(100, Math.max(0, info.progress ?? 0))}%` }}/></div><div className="ai-plan-list">{info.interview_plan.competencies.map((item) => { const covered = info.covered_competencies?.includes(item.id); return <div className="ai-plan-item" key={item.id}><strong>{item.name}</strong><Badge tone={covered ? 'green' : 'neutral'}>{covered ? 'Covered' : `${item.minutes} min`}</Badge><span>{item.category.replaceAll('_', ' ')}</span><p>{item.question_objective}</p></div> })}</div><p className="muted-copy small-copy mt-3">{info.total_question_count ?? 0} questions · {info.primary_question_count ?? 0} primary · {info.current_followup_count ?? 0} current follow-ups</p></Panel> : <Panel title="AI interview plan" description="Prepare a candidate-specific plan from the role requirements and resume before the interview starts."><p className="muted-copy">The plan sets job-related competencies and approximate time allocations. It is saved to this interview and cannot be replaced after the candidate starts.</p>{canPreparePlan ? <Button className="mt-3" variant="secondary" icon={<Sparkles size={14}/>} disabled={preparePlan.isPending} onClick={() => preparePlan.mutate()}>{preparePlan.isPending ? 'Preparing plan…' : 'Prepare interview plan'}</Button> : null}</Panel>}<Panel title="Conversation" description={info.interview_plan ? 'Contextual questions and candidate responses, in sequence.' : 'Questions and responses are saved in the order they are submitted.'}>
      {info.turns.length ? <div className="conversation">{info.turns.map((turn) => <article className={`conversation-turn turn-${turn.speaker}`} key={turn.sequence_number}><div className="turn-marker">{turn.speaker === 'candidate' ? candidate?.name.slice(0,1).toUpperCase() ?? 'C' : turn.speaker === 'interviewer' ? 'I' : 'S'}</div><div className="turn-body"><div className="turn-meta"><strong>{turn.speaker === 'candidate' ? candidate?.name ?? 'Candidate' : turn.speaker === 'interviewer' ? 'Interviewer' : 'System'}</strong><span>Turn {turn.sequence_number}</span><time>{prettyDate(turn.timestamp)}</time></div><p>{turn.message}</p></div></article>)}</div> : <EmptyState icon={<MessageSquareText size={18}/>} title="No conversation turns yet" description="Add the opening question for the candidate. Their responses will appear here."/>}
      {canAddTurn ? <form className="interviewer-compose" onSubmit={form.handleSubmit((values) => addTurn.mutate(values))}><label className="field"><span>Add a question or interviewer note</span><textarea rows={3} placeholder="Ask about a specific project, decision, or skill…" {...form.register('message')}/>{form.formState.errors.message ? <small className="field-error">{form.formState.errors.message.message}</small> : null}</label><div className="compose-footer"><span>Each turn is stored in this interview’s private history.</span><div className="flex gap-2"><Button variant="secondary" size="sm" type="button" icon={<Sparkles size={14}/>} disabled={draftQuestion.isPending} onClick={() => draftQuestion.mutate()}>{draftQuestion.isPending ? 'Drafting…' : 'Draft with AI'}</Button><Button variant="primary" size="sm" type="submit" disabled={addTurn.isPending}>{addTurn.isPending ? 'Saving…' : 'Save interviewer turn'}</Button></div></div></form> : null}
    </Panel><Panel title="Candidate profile" description="Profile details associated with this interview.">{candidate ? <div className="candidate-summary"><div className="candidate-avatar candidate-avatar-large">{candidate.name.slice(0,1).toUpperCase()}</div><div><strong>{candidate.name}</strong><span>{candidate.email || 'No email address'}</span></div><Link to={`/candidates/${candidate.id}`}><Button variant="secondary" size="sm">View profile</Button></Link></div> : <div className="inline-error">Candidate profile is not available.</div>}</Panel>
    </div><aside className="detail-aside"><Panel title="Interview details"><DetailLine icon={<BriefcaseBusinessIcon/>} label="Role" value={job?.title ?? `Job ${info.job_id}`}/><DetailLine icon={<CalendarDays size={15}/>} label="Scheduled" value={prettyDate(info.scheduled_at)}/><DetailLine icon={<Video size={15}/>} label="Started" value={prettyDate(info.started_at)}/><DetailLine icon={<ClipboardList size={15}/>} label="Completed" value={prettyDate(info.completed_at)}/><DetailLine icon={<CalendarDays size={15}/>} label="Invitation expires" value={prettyDate(info.invitation_expires_at)}/><div className="aside-separator"/><div className="completeness-row"><span>Invitation activity</span><strong>{info.invitation_use_count ?? 0}</strong></div><p className="muted-copy small-copy">Counts interview actions. State polling does not increase this number.</p></Panel><Panel title="Evaluation"><p className="muted-copy">Add a human-written evaluation once the conversation has enough evidence to review.</p><Link to={`/evaluations?interview_id=${id}`}><Button variant="secondary" className="w-full mt-3">Open evaluation <ArrowRightIcon/></Button></Link></Panel></aside></div>
    <Modal open={confirmRevoke} title="Revoke this invitation?" description="The candidate will lose access to this interview. This action cannot be undone." onClose={() => setConfirmRevoke(false)}><div className="form-actions"><Button onClick={() => setConfirmRevoke(false)}>Keep invitation</Button><Button variant="danger" disabled={revoke.isPending} onClick={() => revoke.mutate()}>{revoke.isPending ? 'Revoking…' : 'Revoke access'}</Button></div></Modal>
  </>
}

interface DetailLineProps { readonly icon: React.ReactNode; readonly label: string; readonly value: string }
function DetailLine({ icon, label, value }: DetailLineProps) { return <div className="detail-line"><span className="detail-line-icon">{icon}</span><span>{label}</span><strong>{value}</strong></div> }
function BriefcaseBusinessIcon() { return <span className="detail-line-icon-letter">JD</span> }
function ArrowRightIcon() { return <span className="ml-1">→</span> }
