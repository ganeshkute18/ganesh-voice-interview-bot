import { zodResolver } from '@hookform/resolvers/zod'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { ArrowLeft, ArrowRight, BriefcaseBusiness, Copy, Plus, Search, UsersRound, Video } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { useForm } from 'react-hook-form'
import { Link, useParams } from 'react-router-dom'
import { z } from 'zod'
import { Badge, Button, EmptyState, fieldError, LoadingState, Modal, PageHeader, Panel, useToast } from '../components/ui'
import { api } from '../lib/api'
import { keys, useCandidates, useJobs } from '../lib/queries'
import type { Candidate, Job, JobStatus } from '../types'

const jobSchema = z.object({
  title: z.string().trim().min(2, 'Add a role title.').max(180),
  department: z.string().max(120),
  description: z.string().trim().min(8, 'Add a short role description.').max(20_000),
  required_skills: z.string(),
  preferred_skills: z.string(),
  experience_required: z.string().max(120),
  interview_duration: z.string().transform(Number).pipe(z.number().int().min(5).max(180)),
})
type JobFormInput = z.input<typeof jobSchema>
type JobFormValues = z.output<typeof jobSchema>

function skillsFromText(value: string) { return value.split(/[\n,]/).map((item) => item.trim()).filter(Boolean) }
function jobPayload(values: JobFormValues) {
  return { title: values.title, department: values.department || null, description: values.description,
    required_skills: skillsFromText(values.required_skills), preferred_skills: skillsFromText(values.preferred_skills),
    experience_required: values.experience_required || null, interview_duration: values.interview_duration }
}

export function JobsPage() {
  const jobs = useJobs()
  const candidates = useCandidates()
  const [query, setQuery] = useState('')
  const [status, setStatus] = useState<'all' | JobStatus>('all')
  const [open, setOpen] = useState(false)
  const [editing, setEditing] = useState<Job | null>(null)
  const client = useQueryClient()
  const { notify } = useToast()
  const filtered = useMemo(() => (jobs.data ?? []).filter((job) => {
    const matchesQuery = `${job.title} ${job.department ?? ''} ${job.required_skills.join(' ')}`.toLowerCase().includes(query.toLowerCase())
    return matchesQuery && (status === 'all' || job.status === status)
  }), [jobs.data, query, status])
  const saveJob = useMutation({
    mutationFn: ({ id, body }: { id?: number; body: ReturnType<typeof jobPayload> }) => id ? api.updateJob(id, body) : api.createJob(body),
    onSuccess: (_, variables) => { void client.invalidateQueries({ queryKey: keys.jobs }); setOpen(false); setEditing(null); notify(variables.id ? 'Role details updated.' : 'Job created.') },
    onError: (error) => notify(fieldError(error), 'error'),
  })
  const changeStatus = useMutation({
    mutationFn: ({ id, next }: { id: number; next: JobStatus }) => next === 'active' ? api.activateJob(id) : api.closeJob(id),
    onSuccess: () => { void client.invalidateQueries({ queryKey: keys.jobs }); notify('Job status updated.') },
    onError: (error) => notify(fieldError(error), 'error'),
  })
  const removeJob = useMutation({ mutationFn: api.deleteJob, onSuccess: () => { void client.invalidateQueries({ queryKey: keys.jobs }); notify('Job deleted.') }, onError: (error) => notify(fieldError(error), 'error') })
  function openCreate() { setEditing(null); setOpen(true) }
  function openEdit(job: Job) { setEditing(job); setOpen(true) }
  if (jobs.isPending || candidates.isPending) return <LoadingState />
  if (jobs.error) return <div className="notice notice-error">{jobs.error.message}</div>
  return <>
    <PageHeader eyebrow="Hiring plan" title="Jobs" description="Create and manage the roles your team is hiring for." actions={<Button variant="primary" icon={<Plus size={16}/>} onClick={openCreate}>Create job</Button>} />
    <div className="toolbar"><label className="search-field"><Search size={16}/><input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search job titles or skills" aria-label="Search jobs"/></label><select className="filter-select" value={status} onChange={(event) => setStatus(event.target.value as typeof status)} aria-label="Filter jobs by status"><option value="all">All statuses</option><option value="active">Active</option><option value="draft">Draft</option><option value="closed">Closed</option></select><span className="toolbar-count">{filtered.length} {filtered.length === 1 ? 'role' : 'roles'}</span></div>
    <Panel className="flush-panel">
      {filtered.length ? <div className="table-wrap"><table className="data-table"><thead><tr><th>Role</th><th>Status</th><th>Required skills</th><th>Applicants</th><th>Created</th><th aria-label="Actions"/></tr></thead><tbody>{filtered.map((job) => <JobRow key={job.id} job={job} applicantCount={(candidates.data ?? []).filter((candidate) => candidate.applications.some((application) => application.job_id === job.id)).length} onEdit={() => openEdit(job)} onStatus={(next) => changeStatus.mutate({ id: job.id, next })} onDelete={() => { if (window.confirm(`Delete “${job.title}”? Its applications and interviews will also be removed.`)) removeJob.mutate(job.id) }} />)}</tbody></table></div> : <EmptyState icon={<BriefcaseBusiness size={18}/>} title={jobs.data?.length ? 'No jobs match those filters' : 'Your hiring plan starts here'} description={jobs.data?.length ? 'Try a different search or status filter.' : 'Create a role to organize applications and start structured interviews.'} action={!jobs.data?.length ? <Button variant="primary" size="sm" onClick={openCreate} icon={<Plus size={14}/>}>Create your first job</Button> : undefined}/ >}
    </Panel>
    <JobFormModal open={open} initial={editing} pending={saveJob.isPending} onClose={() => setOpen(false)} onSubmit={(values) => saveJob.mutate({ id: editing?.id, body: jobPayload(values) })}/>
  </>
}

interface JobRowProps { readonly job: Job; readonly applicantCount: number; readonly onEdit: () => void; readonly onStatus: (status: JobStatus) => void; readonly onDelete: () => void }
function JobRow({ job, applicantCount, onEdit, onStatus, onDelete }: JobRowProps) {
  return <tr><td><Link className="table-primary" to={`/jobs/${job.id}`}>{job.title}</Link><span className="table-secondary">{job.department || 'No department'}{job.experience_required ? ` · ${job.experience_required}` : ''}</span></td><td><StatusBadge status={job.status}/></td><td><div className="skill-chips">{job.required_skills.slice(0, 3).map((skill) => <span key={skill} className="skill-chip">{skill}</span>)}{job.required_skills.length > 3 ? <span className="skill-chip">+{job.required_skills.length - 3}</span> : null}</div></td><td><span className="table-number"><UsersRound size={14}/>{applicantCount}</span></td><td className="muted-cell">{formatDate(job.created_at)}</td><td><div className="table-actions"><Button size="sm" variant="ghost" onClick={onEdit}>Edit</Button>{job.status === 'active' ? <Button size="sm" variant="ghost" onClick={() => onStatus('closed')}>Close</Button> : <Button size="sm" variant="ghost" onClick={() => onStatus('active')}>Activate</Button>}<Button size="sm" variant="ghost" onClick={onDelete}>Delete</Button></div></td></tr>
}

interface StatusBadgeProps { readonly status: JobStatus | string }
export function StatusBadge({ status }: StatusBadgeProps) {
  const tone = status === 'active' || status === 'completed' || status === 'hired' ? 'green' : status === 'draft' || status === 'invited' || status === 'scheduled' ? 'blue' : status === 'in_progress' || status === 'reviewing' ? 'amber' : status === 'closed' || status === 'cancelled' || status === 'expired' || status === 'rejected' ? 'neutral' : 'neutral'
  return <Badge tone={tone}>{status.replaceAll('_', ' ')}</Badge>
}

interface JobFormModalProps { readonly open: boolean; readonly initial: Job | null; readonly pending: boolean; readonly onClose: () => void; readonly onSubmit: (values: JobFormValues) => void }
function JobFormModal({ open, initial, pending, onClose, onSubmit }: JobFormModalProps) {
  const form = useForm<JobFormInput, unknown, JobFormValues>({ resolver: zodResolver(jobSchema), defaultValues: { title: '', department: '', description: '', required_skills: '', preferred_skills: '', experience_required: '', interview_duration: '30' } })
  useEffect(() => {
    form.reset(initial ? { title: initial.title, department: initial.department ?? '', description: initial.description, required_skills: initial.required_skills.join(', '), preferred_skills: initial.preferred_skills.join(', '), experience_required: initial.experience_required ?? '', interview_duration: String(initial.interview_duration) } : { title: '', department: '', description: '', required_skills: '', preferred_skills: '', experience_required: '', interview_duration: '30' })
  }, [initial, form])
  return <Modal open={open} title={initial ? 'Edit job details' : 'Create a job'} description="Define the role and the skills you will evaluate during interviews." onClose={onClose} wide>
    <form className="form-stack" onSubmit={form.handleSubmit(onSubmit)} noValidate>
      <div className="form-grid"><label className="field"><span>Job title</span><input placeholder="Senior product designer" {...form.register('title')}/>{form.formState.errors.title ? <small className="field-error">{form.formState.errors.title.message}</small> : null}</label><label className="field"><span>Department</span><input placeholder="Design" {...form.register('department')}/></label></div>
      <label className="field"><span>Job description</span><textarea rows={4} placeholder="Describe the role, outcomes, and responsibilities..." {...form.register('description')}/>{form.formState.errors.description ? <small className="field-error">{form.formState.errors.description.message}</small> : null}</label>
      <div className="form-grid"><label className="field"><span>Required skills</span><textarea rows={2} placeholder="Research, prototyping, systems" {...form.register('required_skills')}/><small>Separate skills with commas.</small></label><label className="field"><span>Preferred skills</span><textarea rows={2} placeholder="Accessibility, facilitation" {...form.register('preferred_skills')}/></label></div>
      <div className="form-grid"><label className="field"><span>Experience</span><input placeholder="5+ years" {...form.register('experience_required')}/></label><label className="field"><span>Interview length (minutes)</span><input type="number" min="5" max="180" {...form.register('interview_duration')}/>{form.formState.errors.interview_duration ? <small className="field-error">Interview length must be 5–180 minutes.</small> : null}</label></div>
      <div className="form-actions"><Button type="button" onClick={onClose}>Cancel</Button><Button variant="primary" type="submit" disabled={pending}>{pending ? 'Saving…' : initial ? 'Save changes' : 'Create job'}</Button></div>
    </form>
  </Modal>
}

export function JobDetailPage() {
  const id = Number(useParams().jobId)
  const client = useQueryClient()
  const job = useQuery({ queryKey: ['job', id], queryFn: () => api.job(id), enabled: Number.isFinite(id) })
  const applicants = useCandidates({ job_id: id })
  const [invite, setInvite] = useState<{ candidate: Candidate; applicationId: number } | null>(null)
  const [invitationUrl, setInvitationUrl] = useState('')
  const [scheduledAt, setScheduledAt] = useState('')
  const { notify } = useToast()
  const createInvite = useMutation({
    mutationFn: (applicationId: number) => api.createInterview(applicationId, scheduledAt ? new Date(scheduledAt).toISOString() : undefined),
    onSuccess: (data) => {
      setInvitationUrl(new URL(data.invitation_path, window.location.origin).toString())
      setInvite(null)
      setScheduledAt('')
      void client.invalidateQueries({ queryKey: keys.interviews })
      notify('Interview invitation link created.')
    },
    onError: (error) => notify(fieldError(error), 'error'),
  })
  if (job.isPending) return <LoadingState />
  if (job.error) return <div className="notice notice-error">{job.error.message}</div>
  const role = job.data!
  return <>
    <div className="detail-back"><Link to="/jobs"><ArrowLeft size={15}/> All jobs</Link></div>
    <PageHeader eyebrow={role.department || 'Job details'} title={role.title} description={role.description} actions={<><StatusBadge status={role.status}/><Link to="/candidates"><Button variant="secondary" icon={<UsersRound size={15}/>}>Candidates</Button></Link></>}/>
    <div className="detail-grid"><div className="detail-main">
      <Panel title="Role profile" description="The requirements your team will use to review candidates."><div className="role-facts"><Fact label="Department" value={role.department || 'Not specified'}/><Fact label="Experience" value={role.experience_required || 'Not specified'}/><Fact label="Interview length" value={`${role.interview_duration} minutes`}/><Fact label="Created" value={formatDate(role.created_at)}/></div><div className="role-description"><h3>Role description</h3><p>{role.description}</p><h3>Required skills</h3><div className="skill-chips">{role.required_skills.length ? role.required_skills.map((skill) => <span className="skill-chip" key={skill}>{skill}</span>) : <span className="muted-cell">No required skills added</span>}</div>{role.preferred_skills.length ? <><h3>Preferred skills</h3><div className="skill-chips">{role.preferred_skills.map((skill) => <span className="skill-chip" key={skill}>{skill}</span>)}</div></> : null}</div></Panel>
      <Panel className="flush-panel" title="Applications" description={`${applicants.data?.length ?? 0} candidate${applicants.data?.length === 1 ? '' : 's'} associated with this job.`}>
        {applicants.isPending ? <LoadingState/> : applicants.error ? <div className="inline-error">{applicants.error.message}</div> : applicants.data?.length ? <div className="table-wrap"><table className="data-table"><thead><tr><th>Candidate</th><th>Experience</th><th>Skills</th><th>Stage</th><th/></tr></thead><tbody>{applicants.data.map((candidate) => <tr key={candidate.id}><td><Link className="table-primary" to={`/candidates/${candidate.id}`}>{candidate.name}</Link><span className="table-secondary">{candidate.email || 'No email address'}</span></td><td>{candidate.experience || '—'}</td><td><div className="skill-chips">{candidate.skills.slice(0, 2).map((skill) => <span className="skill-chip" key={skill}>{skill}</span>)}</div></td><td><StatusBadge status={candidate.applications.find((app) => app.job_id === role.id)?.application_status ?? 'new'}/></td><td><div className="table-actions"><Link to={`/candidates/${candidate.id}`}><Button variant="ghost" size="sm">Profile</Button></Link><Button variant="secondary" size="sm" icon={<Video size={14}/>} onClick={() => { const app = candidate.applications.find((item) => item.job_id === role.id); if (app) setInvite({ candidate, applicationId: app.id }) }}>Invite</Button></div></td></tr>)}</tbody></table></div> : <EmptyState icon={<UsersRound size={18}/>} title="No applications yet" description="Candidates associated with this role will appear here." action={<Link to="/candidates"><Button size="sm">Add a candidate</Button></Link>}/ >}
      </Panel>
    </div><aside className="detail-aside"><Panel title="At a glance"><div className="aside-stat"><strong>{applicants.data?.length ?? 0}</strong><span>Applicants</span></div><div className="aside-stat"><strong>{applicants.data?.reduce((total, candidate) => total + candidate.applications.filter((app) => app.job_id === role.id && app.application_status === 'interview').length, 0) ?? 0}</strong><span>In interview stage</span></div><div className="aside-stat"><strong>{applicants.data?.reduce((total, candidate) => total + (candidate.skills?.length ?? 0), 0) ?? 0}</strong><span>Candidate skill tags</span></div><Link to="/candidates"><Button variant="secondary" className="w-full mt-3">Browse candidates <ArrowRight size={14}/></Button></Link></Panel><Panel title="Interview approach"><p className="muted-copy">Keep each conversation focused on the role’s stated skills. Recruiter notes and candidate answers stay attached to the interview record.</p></Panel></aside></div>
    <Modal open={Boolean(invite)} title="Invite to an interview" description={invite ? `Create a private interview link for ${invite.candidate.name}.` : undefined} onClose={() => { setInvite(null); setScheduledAt('') }}><div className="form-stack"><div className="notice">The candidate can open this link without a recruiter account. Anyone with the link can access this specific interview until it expires or is revoked.</div><label className="field"><span>Schedule interview (optional)</span><input type="datetime-local" value={scheduledAt} min={new Date(Date.now() - 60000).toISOString().slice(0, 16)} onChange={(event) => setScheduledAt(event.target.value)} /><small>Leave blank to let the candidate start immediately. Times use your local timezone.</small></label><div className="form-actions"><Button onClick={() => { setInvite(null); setScheduledAt('') }}>Cancel</Button><Button variant="primary" disabled={createInvite.isPending} onClick={() => invite && createInvite.mutate(invite.applicationId)}>{createInvite.isPending ? 'Creating…' : 'Create invitation'}</Button></div></div></Modal>
    <Modal open={Boolean(invitationUrl)} title="Invitation link created" description="Copy this private link and share it with the candidate. The token is only shown once." onClose={() => setInvitationUrl('')} wide><div className="invite-link-box"><code>{invitationUrl}</code><Button variant="secondary" icon={<Copy size={14}/>} onClick={() => { void navigator.clipboard.writeText(invitationUrl); notify('Invitation link copied.') }}>Copy link</Button></div><div className="notice notice-success mt-4">This link grants access to one interview. You can revoke it from the interview record.</div></Modal>
  </>
}

interface FactProps { readonly label: string; readonly value: string }
function Fact({ label, value }: FactProps) { return <div className="role-fact"><span>{label}</span><strong>{value}</strong></div> }

function formatDate(value: string) { return new Intl.DateTimeFormat(undefined, { dateStyle: 'medium' }).format(new Date(value)) }
