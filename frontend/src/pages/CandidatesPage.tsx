import { zodResolver } from '@hookform/resolvers/zod'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import { ArrowLeft, ArrowRight, FilePlus2, FileText, Plus, Search, Upload, UsersRound, Video } from 'lucide-react'
import { useDeferredValue, useEffect, useMemo, useState } from 'react'
import { useForm } from 'react-hook-form'
import { Link, useParams, useSearchParams } from 'react-router-dom'
import { z } from 'zod'
import { Badge, Button, EmptyState, fieldError, LoadingState, Modal, PageHeader, Panel, useToast } from '../components/ui'
import { StatusBadge } from './JobsPage'
import { api } from '../lib/api'
import { keys, useCandidate, useCandidates, useJobs } from '../lib/queries'

const candidateSchema = z.object({
  name: z.string().trim().min(1, 'Enter the candidate’s name.').max(160),
  email: z.union([z.email('Enter a valid email address.'), z.literal('')]),
  phone: z.string().max(40),
  experience: z.string().max(120),
  skills: z.string(),
  education: z.string(),
})
type CandidateValues = z.infer<typeof candidateSchema>
const toList = (value: string) => value.split(/[\n,]/).map((item) => item.trim()).filter(Boolean)

export function CandidatesPage() {
  const [searchParams, setSearchParams] = useSearchParams()
  const [search, setSearch] = useState(searchParams.get('q') ?? '')
  const [status, setStatus] = useState(searchParams.get('status') ?? '')
  const [jobId, setJobId] = useState(searchParams.get('job_id') ?? '')
  const [modal, setModal] = useState<'create' | 'upload' | null>(null)
  const deferred = useDeferredValue(search)
  const candidates = useCandidates({ q: deferred || undefined, status: status || undefined, job_id: jobId ? Number(jobId) : undefined })
  const jobs = useJobs()
  const client = useQueryClient()
  const { notify } = useToast()
  const newCandidate = useMutation({ mutationFn: (values: CandidateValues) => api.createCandidate({ name: values.name, email: values.email || null, phone: values.phone || null, experience: values.experience || null, skills: toList(values.skills), education: toList(values.education) }), onSuccess: () => { void client.invalidateQueries({ queryKey: keys.candidates }); setModal(null); notify('Candidate profile created.') }, onError: (error) => notify(fieldError(error), 'error') })
  const upload = useMutation({ mutationFn: api.uploadCandidate, onSuccess: () => { void client.invalidateQueries({ queryKey: keys.candidates }); setModal(null); notify('Resume uploaded and candidate profile created.') }, onError: (error) => notify(fieldError(error), 'error') })
  const candidateRows = candidates.data ?? []
  const jobMap = useMemo(() => new Map((jobs.data ?? []).map((job) => [job.id, job.title])), [jobs.data])
  function updateFilter(next: { q?: string; status?: string; job_id?: string }) {
    const values = { q: search, status, job_id: jobId, ...next }
    setSearchParams(Object.fromEntries(Object.entries(values).filter(([, value]) => Boolean(value))))
  }
  if (candidates.isPending || jobs.isPending) return <LoadingState />
  if (candidates.error) return <div className="notice notice-error">{candidates.error.message}</div>
  return <>
    <PageHeader eyebrow="Talent pool" title="Candidates" description="Keep candidate profiles, applications, and interview progress in one place." actions={<><Button variant="secondary" icon={<Upload size={15}/>} onClick={() => setModal('upload')}>Upload resume</Button><Button variant="primary" icon={<Plus size={15}/>} onClick={() => setModal('create')}>Add candidate</Button></>} />
    <div className="toolbar"><label className="search-field"><Search size={16}/><input value={search} onChange={(event) => { setSearch(event.target.value); updateFilter({ q: event.target.value }) }} placeholder="Search name, email, or skill" aria-label="Search candidates"/></label><select className="filter-select" value={status} onChange={(event) => { setStatus(event.target.value); updateFilter({ status: event.target.value }) }} aria-label="Filter candidates by application status"><option value="">All stages</option><option value="new">New</option><option value="reviewing">Reviewing</option><option value="interview">Interview</option><option value="shortlisted">Shortlisted</option><option value="rejected">Rejected</option><option value="hired">Hired</option></select><select className="filter-select" value={jobId} onChange={(event) => { setJobId(event.target.value); updateFilter({ job_id: event.target.value }) }} aria-label="Filter candidates by job"><option value="">All jobs</option>{(jobs.data ?? []).map((job) => <option value={job.id} key={job.id}>{job.title}</option>)}</select><span className="toolbar-count">{candidateRows.length} candidates</span></div>
    <Panel className="flush-panel">
      {candidateRows.length ? <div className="table-wrap"><table className="data-table"><thead><tr><th>Candidate</th><th>Applications</th><th>Experience</th><th>Skills</th><th>Added</th><th/></tr></thead><tbody>{candidateRows.map((candidate) => <tr key={candidate.id}><td><Link className="table-primary" to={`/candidates/${candidate.id}`}>{candidate.name}</Link><span className="table-secondary">{candidate.email || 'No email address'}</span></td><td>{candidate.applications.length ? <div className="application-list">{candidate.applications.slice(0, 2).map((application) => <span key={application.id}><span>{jobMap.get(application.job_id) ?? 'Job'}</span><StatusBadge status={application.application_status}/></span>)}{candidate.applications.length > 2 ? <small>+{candidate.applications.length - 2} more</small> : null}</div> : <span className="muted-cell">No applications</span>}</td><td>{candidate.experience || '—'}</td><td><div className="skill-chips">{candidate.skills.slice(0, 3).map((skill) => <span key={skill} className="skill-chip">{skill}</span>)}{candidate.skills.length > 3 ? <span className="skill-chip">+{candidate.skills.length - 3}</span> : null}</div></td><td className="muted-cell">{shortDate(candidate.created_at)}</td><td><Link to={`/candidates/${candidate.id}`}><Button variant="ghost" size="sm">View profile <ArrowRight size={13}/></Button></Link></td></tr>)}</tbody></table></div> : <EmptyState icon={<UsersRound size={18}/>} title={candidates.data?.length || search || status || jobId ? 'No candidates match those filters' : 'Start building your talent pool'} description={candidates.data?.length || search || status || jobId ? 'Adjust your search or clear one of the filters.' : 'Create a profile or upload a resume. Candidate records stay private to your recruiter account.'} action={!candidates.data?.length && !search && !status && !jobId ? <div className="flex gap-2"><Button size="sm" onClick={() => setModal('upload')} icon={<Upload size={14}/>}>Upload resume</Button><Button size="sm" variant="primary" onClick={() => setModal('create')} icon={<Plus size={14}/>}>Add candidate</Button></div> : undefined}/ >}
    </Panel>
    <CandidateFormModal open={modal === 'create'} pending={newCandidate.isPending} onClose={() => setModal(null)} onSubmit={(values) => newCandidate.mutate(values)}/>
    <ResumeUploadModal open={modal === 'upload'} pending={upload.isPending} jobs={jobs.data ?? []} onClose={() => setModal(null)} onSubmit={(form) => upload.mutate(form)}/>
  </>
}

interface CandidateFormModalProps { readonly open: boolean; readonly pending: boolean; readonly onClose: () => void; readonly onSubmit: (values: CandidateValues) => void }
function CandidateFormModal({ open, pending, onClose, onSubmit }: CandidateFormModalProps) {
  const form = useForm<CandidateValues>({ resolver: zodResolver(candidateSchema), defaultValues: { name: '', email: '', phone: '', experience: '', skills: '', education: '' } })
  useEffect(() => { if (open) form.reset({ name: '', email: '', phone: '', experience: '', skills: '', education: '' }) }, [open, form])
  return <Modal open={open} title="Add candidate" description="Create a candidate record for your recruiter workspace." onClose={onClose} wide><form className="form-stack" onSubmit={form.handleSubmit(onSubmit)} noValidate>
    <div className="form-grid"><label className="field"><span>Candidate name</span><input placeholder="Full name" {...form.register('name')}/>{form.formState.errors.name ? <small className="field-error">{form.formState.errors.name.message}</small> : null}</label><label className="field"><span>Email address</span><input type="email" placeholder="candidate@example.com" {...form.register('email')}/>{form.formState.errors.email ? <small className="field-error">{form.formState.errors.email.message}</small> : null}</label></div>
    <div className="form-grid"><label className="field"><span>Phone</span><input placeholder="Optional" {...form.register('phone')}/></label><label className="field"><span>Experience</span><input placeholder="e.g. 4 years" {...form.register('experience')}/></label></div>
    <div className="form-grid"><label className="field"><span>Skills</span><textarea rows={2} placeholder="Research, facilitation, Python" {...form.register('skills')}/><small>Separate skills with commas.</small></label><label className="field"><span>Education</span><textarea rows={2} placeholder="Degree, institution" {...form.register('education')}/></label></div>
    <div className="form-actions"><Button type="button" onClick={onClose}>Cancel</Button><Button variant="primary" type="submit" disabled={pending}>{pending ? 'Saving…' : 'Create profile'}</Button></div>
  </form></Modal>
}

interface ResumeUploadModalProps { readonly open: boolean; readonly pending: boolean; readonly jobs: { id: number; title: string }[]; readonly onClose: () => void; readonly onSubmit: (form: FormData) => void }
function ResumeUploadModal({ open, pending, jobs, onClose, onSubmit }: ResumeUploadModalProps) {
  const form = useForm<{ name: string; email: string; phone: string; experience: string; job_id: string }>({ defaultValues: { name: '', email: '', phone: '', experience: '', job_id: '' } })
  const [file, setFile] = useState<File | null>(null)
  const [issue, setIssue] = useState('')
  useEffect(() => { if (open) { form.reset({ name: '', email: '', phone: '', experience: '', job_id: '' }); setFile(null); setIssue('') } }, [open, form])
  function submit(values: { name: string; email: string; phone: string; experience: string; job_id: string }) {
    if (!file) { setIssue('Choose a PDF or DOCX resume.'); return }
    if (!/\.(pdf|docx)$/i.test(file.name)) { setIssue('Only PDF and DOCX resumes are supported.'); return }
    if (file.size > 10 * 1024 * 1024) { setIssue('The resume must be 10 MB or smaller.'); return }
    const body = new FormData()
    Object.entries(values).forEach(([key, value]) => { if (value) body.append(key, value) })
    body.append('file', file)
    onSubmit(body)
  }
  return <Modal open={open} title="Upload a resume" description="We’ll extract the text and save the original file in private storage." onClose={onClose} wide><form className="form-stack" onSubmit={form.handleSubmit(submit)}>
    <label className="upload-drop"><input type="file" accept=".pdf,.docx,application/pdf,application/vnd.openxmlformats-officedocument.wordprocessingml.document" onChange={(event) => { setFile(event.target.files?.[0] ?? null); setIssue('') }}/><span className="upload-icon"><FilePlus2 size={18}/></span><strong>{file?.name ?? 'Choose a resume to upload'}</strong><small>PDF or DOCX · Up to 10 MB</small></label>
    {issue ? <small className="field-error">{issue}</small> : null}
    <div className="form-grid"><label className="field"><span>Candidate name</span><input {...form.register('name', { required: 'Enter the candidate’s name.' })} placeholder="Full name"/>{form.formState.errors.name ? <small className="field-error">{form.formState.errors.name.message}</small> : null}</label><label className="field"><span>Email address</span><input type="email" {...form.register('email')} placeholder="Optional"/></label></div>
    <div className="form-grid"><label className="field"><span>Phone</span><input {...form.register('phone')} placeholder="Optional"/></label><label className="field"><span>Experience</span><input {...form.register('experience')} placeholder="Optional"/></label></div>
    <label className="field"><span>Associate with a job</span><select {...form.register('job_id')}><option value="">No application yet</option>{jobs.map((job) => <option key={job.id} value={job.id}>{job.title}</option>)}</select></label>
    <div className="form-actions"><Button type="button" onClick={onClose}>Cancel</Button><Button variant="primary" type="submit" disabled={pending} icon={<Upload size={14}/>}>{pending ? 'Uploading…' : 'Upload and create profile'}</Button></div>
  </form></Modal>
}

export function CandidateDetailPage() {
  const id = Number(useParams().candidateId)
  const candidate = useCandidate(id)
  const jobs = useJobs()
  const client = useQueryClient()
  const { notify } = useToast()
  const [jobId, setJobId] = useState('')
  const associate = useMutation({ mutationFn: () => api.associateCandidate(id, Number(jobId)), onSuccess: () => { setJobId(''); void client.invalidateQueries({ queryKey: keys.candidate(id) }); void client.invalidateQueries({ queryKey: keys.candidates }); notify('Candidate added to the job.') }, onError: (error) => notify(fieldError(error), 'error') })
  const editSchema = z.object({ name: z.string().trim().min(1).max(160), email: z.union([z.email(), z.literal('')]), phone: z.string().max(40), experience: z.string().max(120), skills: z.string(), education: z.string(), recruiter_notes: z.string().max(5000) })
  type EditValues = z.infer<typeof editSchema>
  const form = useForm<EditValues>({ resolver: zodResolver(editSchema) })
  const [editing, setEditing] = useState(false)
  const update = useMutation({ mutationFn: (values: EditValues) => api.updateCandidate(id, { name: values.name, email: values.email || null, phone: values.phone || null, experience: values.experience || null, skills: toList(values.skills), education: toList(values.education), recruiter_notes: values.recruiter_notes }), onSuccess: () => { void client.invalidateQueries({ queryKey: keys.candidate(id) }); void client.invalidateQueries({ queryKey: keys.candidates }); setEditing(false); notify('Candidate profile updated.') }, onError: (error) => notify(fieldError(error), 'error') })
  const download = useMutation({ mutationFn: () => api.downloadResume(id), onSuccess: (blob) => { const url = URL.createObjectURL(blob); const link = document.createElement('a'); link.href = url; link.download = `candidate-${id}-resume`; link.click(); window.setTimeout(() => URL.revokeObjectURL(url), 1000) }, onError: (error) => notify(fieldError(error), 'error') })
  const info = candidate.data
  if (candidate.isPending || jobs.isPending) return <LoadingState />
  if (candidate.error) return <div className="notice notice-error">{candidate.error.message}</div>
  const applications = info!.applications
  const availableJobs = (jobs.data ?? []).filter((job) => !applications.some((application) => application.job_id === job.id))
  return <>
    <div className="detail-back"><Link to="/candidates"><ArrowLeft size={15}/> All candidates</Link></div>
    <PageHeader eyebrow="Candidate profile" title={info!.name} description={info!.email || 'No email address provided'} actions={<><Button variant="secondary" icon={<FileText size={15}/>} disabled={download.isPending || !info!.resume_text} onClick={() => download.mutate()}>{download.isPending ? 'Preparing…' : 'Download resume'}</Button><Button variant="primary" onClick={() => { form.reset({ name: info!.name, email: info!.email ?? '', phone: info!.phone ?? '', experience: info!.experience ?? '', skills: info!.skills.join(', '), education: info!.education.join(', '), recruiter_notes: info!.recruiter_notes ?? '' }); setEditing(true) }}>Edit profile</Button></>}/>
    <div className="detail-grid"><div className="detail-main"><Panel title="Candidate overview"><div className="role-facts"><Fact label="Experience" value={info!.experience || 'Not specified'}/><Fact label="Phone" value={info!.phone || 'Not specified'}/><Fact label="Added" value={shortDate(info!.created_at)}/><Fact label="Applications" value={String(applications.length)}/></div><div className="role-description"><h3>Skills</h3>{info!.skills.length ? <div className="skill-chips">{info!.skills.map((skill) => <span className="skill-chip" key={skill}>{skill}</span>)}</div> : <p className="muted-copy">No skills have been added to this profile.</p>}<h3>Education</h3>{info!.education.length ? <ul className="detail-list">{info!.education.map((education) => <li key={education}>{education}</li>)}</ul> : <p className="muted-copy">No education details have been added.</p>}</div></Panel>
      <Panel className="flush-panel" title="Applications" description="Jobs this candidate is associated with.">{applications.length ? <div className="table-wrap"><table className="data-table"><thead><tr><th>Job</th><th>Stage</th><th/></tr></thead><tbody>{applications.map((application) => <tr key={application.id}><td><Link className="table-link" to={`/jobs/${application.job_id}`}>{jobs.data?.find((job) => job.id === application.job_id)?.title ?? `Job ${application.job_id}`}</Link></td><td><StatusBadge status={application.application_status}/></td><td><Button variant="secondary" size="sm" icon={<Video size={14}/>} onClick={() => window.location.assign(`/jobs/${application.job_id}`)}>Open job</Button></td></tr>)}</tbody></table></div> : <EmptyState title="No applications yet" description="Associate this candidate with an open role to create an application and send interview invitations."/>}
      {availableJobs.length ? <div className="associate-row"><select className="filter-select" aria-label="Choose a job" value={jobId} onChange={(event) => setJobId(event.target.value)}><option value="">Choose a job…</option>{availableJobs.map((job) => <option key={job.id} value={job.id}>{job.title}</option>)}</select><Button variant="secondary" size="sm" disabled={!jobId || associate.isPending} onClick={() => associate.mutate()}>{associate.isPending ? 'Adding…' : 'Add to job'}</Button></div> : null}</Panel>
      <Panel title="Resume text" description="Extracted text from the uploaded document.">{info!.resume_text ? <pre className="resume-preview">{info!.resume_text}</pre> : <EmptyState icon={<FileText size={17}/>} title="No resume text stored" description="Upload a resume from the Candidates page to attach a document and extracted text."/>}</Panel>
      <Panel title="Recruiter notes" description="Private notes for this candidate.">{info!.recruiter_notes ? <p className="muted-copy">{info!.recruiter_notes}</p> : <EmptyState title="No recruiter notes" description="Add private notes while editing this candidate profile."/>}</Panel>
    </div><aside className="detail-aside"><Panel title="Profile completeness"><div className="completeness-row"><span>Contact information</span><Badge tone={info!.email || info!.phone ? 'green' : 'amber'}>{info!.email || info!.phone ? 'Added' : 'Missing'}</Badge></div><div className="completeness-row"><span>Skills</span><Badge tone={info!.skills.length ? 'green' : 'amber'}>{info!.skills.length ? `${info!.skills.length} added` : 'Missing'}</Badge></div><div className="completeness-row"><span>Resume</span><Badge tone={info!.resume_text ? 'green' : 'neutral'}>{info!.resume_text ? 'Uploaded' : 'Not uploaded'}</Badge></div></Panel><Panel title="Privacy"><p className="muted-copy">Candidate profiles and uploaded resumes are available only to your recruiter account. Resume downloads pass through an ownership check.</p></Panel></aside></div>
    <Modal open={editing} title="Edit candidate profile" description="Update the candidate details saved to your workspace." onClose={() => setEditing(false)} wide><form className="form-stack" onSubmit={form.handleSubmit((values) => update.mutate(values))}><div className="form-grid"><label className="field"><span>Name</span><input {...form.register('name')}/></label><label className="field"><span>Email</span><input type="email" {...form.register('email')}/></label></div><div className="form-grid"><label className="field"><span>Phone</span><input {...form.register('phone')}/></label><label className="field"><span>Experience</span><input {...form.register('experience')}/></label></div><div className="form-grid"><label className="field"><span>Skills</span><textarea rows={3} {...form.register('skills')}/></label><label className="field"><span>Education</span><textarea rows={3} {...form.register('education')}/></label></div><label className="field"><span>Private recruiter notes</span><textarea rows={4} maxLength={5000} {...form.register('recruiter_notes')}/></label><div className="form-actions"><Button type="button" onClick={() => setEditing(false)}>Cancel</Button><Button variant="primary" type="submit" disabled={update.isPending}>{update.isPending ? 'Saving…' : 'Save changes'}</Button></div></form></Modal>
  </>
}

function shortDate(value: string) { return new Intl.DateTimeFormat(undefined, { month: 'short', day: 'numeric', year: 'numeric' }).format(new Date(value)) }
interface FactProps { readonly label: string; readonly value: string }
function Fact({ label, value }: FactProps) { return <div className="role-fact"><span>{label}</span><strong>{value}</strong></div> }
