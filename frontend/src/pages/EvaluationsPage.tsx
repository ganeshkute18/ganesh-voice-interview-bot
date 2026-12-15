import { zodResolver } from '@hookform/resolvers/zod'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import { ArrowRight, ClipboardCheck, Save, Search, Sparkles } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { useForm } from 'react-hook-form'
import { Link, useSearchParams } from 'react-router-dom'
import { z } from 'zod'
import { Button, EmptyState, fieldError, LoadingState, PageHeader, Panel, useToast } from '../components/ui'
import { api } from '../lib/api'
import { keys, useAIStatus, useCandidates, useEvaluations, useInterviews, useJobs } from '../lib/queries'

const evaluationSchema = z.object({
  interview_id: z.string().min(1, 'Choose an interview.'),
  scoreLines: z.string(),
  strengths: z.string(),
  improvement_areas: z.string(),
  summary: z.string().max(12_000),
})
type EvaluationInput = z.infer<typeof evaluationSchema>
function splitList(value: string) { return value.split(/[\n,]/).map((item) => item.trim()).filter(Boolean) }
function parseScoreLines(value: string) { return Object.fromEntries(value.split('\n').map((line) => line.split(':')).filter((parts) => parts.length >= 2 && parts[0].trim() && parts.slice(1).join(':').trim()).map((parts) => { const raw = parts.slice(1).join(':').trim(); try { const parsed: unknown = JSON.parse(raw); if (typeof parsed === 'string' || typeof parsed === 'number') return [parts[0].trim(), parsed]; if (parsed !== null && typeof parsed === 'object' && !Array.isArray(parsed)) return [parts[0].trim(), parsed as Record<string, unknown>]; return [parts[0].trim(), raw] } catch { return [parts[0].trim(), raw] } })) }

export function EvaluationsPage() {
  const [searchParams] = useSearchParams()
  const evaluations = useEvaluations()
  const interviews = useInterviews()
  const candidates = useCandidates()
  const jobs = useJobs()
  const aiStatus = useAIStatus()
  const client = useQueryClient()
  const { notify } = useToast()
  const [query, setQuery] = useState('')
  const form = useForm<EvaluationInput>({ resolver: zodResolver(evaluationSchema), defaultValues: { interview_id: searchParams.get('interview_id') ?? '', scoreLines: '', strengths: '', improvement_areas: '', summary: '' } })
  const selectedId = Number(form.watch('interview_id'))
  const selectedEvaluation = evaluations.data?.find((item) => item.interview_id === selectedId)
  useEffect(() => {
    if (selectedEvaluation) form.reset({ interview_id: String(selectedId), scoreLines: Object.entries(selectedEvaluation.criterion_scores).map(([key, value]) => `${key}: ${typeof value === 'object' ? JSON.stringify(value) : value}`).join('\n'), strengths: selectedEvaluation.strengths.join('\n'), improvement_areas: selectedEvaluation.improvement_areas.join('\n'), summary: selectedEvaluation.summary })
    else if (selectedId) form.reset({ interview_id: String(selectedId), scoreLines: '', strengths: '', improvement_areas: '', summary: '' })
  }, [selectedId, selectedEvaluation, form])
  const save = useMutation({ mutationFn: (values: EvaluationInput) => api.saveEvaluation(Number(values.interview_id), { criterion_scores: parseScoreLines(values.scoreLines), strengths: splitList(values.strengths), improvement_areas: splitList(values.improvement_areas), summary: values.summary }), onSuccess: () => { void client.invalidateQueries({ queryKey: keys.evaluations }); notify('Evaluation saved.') }, onError: (error) => notify(fieldError(error), 'error') })
  const generate = useMutation({ mutationFn: (id: number) => api.generateEvaluation(id), onSuccess: (draft) => { form.reset({ interview_id: String(draft.interview_id), scoreLines: Object.entries(draft.criterion_scores).map(([key, value]) => `${key}: ${JSON.stringify(value)}`).join('\n'), strengths: draft.strengths.join('\n'), improvement_areas: draft.improvement_areas.join('\n'), summary: draft.summary }); void client.invalidateQueries({ queryKey: keys.evaluations }); notify('AI evidence draft created. Review and edit it before saving.') }, onError: (error) => notify(fieldError(error), 'error') })
  const candidateMap = useMemo(() => new Map((candidates.data ?? []).map((candidate) => [candidate.id, candidate.name])), [candidates.data])
  const jobMap = useMemo(() => new Map((jobs.data ?? []).map((job) => [job.id, job.title])), [jobs.data])
  const filtered = (evaluations.data ?? []).filter((item) => `${candidateMap.get(interviews.data?.find((interview) => interview.id === item.interview_id)?.candidate_id ?? 0) ?? ''} ${jobMap.get(interviews.data?.find((interview) => interview.id === item.interview_id)?.job_id ?? 0) ?? ''}`.toLowerCase().includes(query.toLowerCase()))
  if (evaluations.isPending || interviews.isPending || candidates.isPending || jobs.isPending) return <LoadingState />
  if (evaluations.error) return <div className="notice notice-error">{evaluations.error.message}</div>
  const completedInterviews = (interviews.data ?? []).filter((item) => item.status === 'completed')
  const activeProvider = aiStatus.data?.providers[aiStatus.data.provider]
  return <><PageHeader eyebrow="Human review" title="Evaluations" description="Record structured, evidence-based feedback after the conversation."/>
    <div className="evaluation-layout"><div><div className="toolbar"><label className="search-field"><Search size={16}/><input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search evaluations" aria-label="Search evaluations"/></label><span className="toolbar-count">{filtered.length} evaluations</span></div><Panel className="flush-panel">{filtered.length ? <div className="table-wrap"><table className="data-table"><thead><tr><th>Candidate</th><th>Role</th><th>Reviewed</th><th>Summary</th><th/></tr></thead><tbody>{filtered.map((item) => { const interview = interviews.data?.find((record) => record.id === item.interview_id); return <tr key={item.id}><td><span className="table-primary">{candidateMap.get(interview?.candidate_id ?? 0) ?? `Candidate ${interview?.candidate_id ?? ''}`}</span><span className="table-secondary">Interview #{item.interview_id}</span></td><td>{jobMap.get(interview?.job_id ?? 0) ?? '—'}</td><td className="muted-cell">{new Intl.DateTimeFormat(undefined, { dateStyle: 'medium' }).format(new Date(item.created_at))}</td><td className="evaluation-summary-cell">{item.summary || 'No summary added'}</td><td><Button variant="ghost" size="sm" onClick={() => form.setValue('interview_id', String(item.interview_id))}>Edit</Button></td></tr> })}</tbody></table></div> : <EmptyState icon={<ClipboardCheck size={18}/>} title={evaluations.data?.length ? 'No evaluations match' : 'No evaluations recorded'} description={evaluations.data?.length ? 'Try another candidate or role search.' : 'Choose a completed interview to record a recruiter evaluation. No AI-generated score is shown here.'}/>}</Panel></div>
      <Panel className="evaluation-editor" title={selectedEvaluation ? 'Edit evaluation' : 'New evaluation'} description="Review an evidence-based draft or capture feedback in your own words."><form className="form-stack" onSubmit={form.handleSubmit((values) => save.mutate(values))}><label className="field"><span>Interview</span><select {...form.register('interview_id')}><option value="">Choose a completed interview…</option>{completedInterviews.map((interview) => <option key={interview.id} value={interview.id}>{candidateMap.get(interview.candidate_id) ?? `Candidate ${interview.candidate_id}`} · {jobMap.get(interview.job_id) ?? 'Job'} · #{interview.id}</option>)}</select>{form.formState.errors.interview_id ? <small className="field-error">{form.formState.errors.interview_id.message}</small> : null}</label>{selectedId ? <Button type="button" variant="secondary" icon={<Sparkles size={15}/>} disabled={generate.isPending || !activeProvider?.ready} onClick={() => generate.mutate(selectedId)}>{generate.isPending ? 'Generating evidence draft…' : selectedEvaluation?.ai_draft ? 'Regenerate AI draft' : 'Generate AI evidence draft'}</Button> : null}{selectedEvaluation?.ai_draft ? <div className="notice">AI generated draft. Verify every cited quote and revise the assessment before saving.</div> : null}{!activeProvider?.ready ? <div className="notice">AI draft generation is unavailable until the selected provider is configured and its free tier is confirmed. You can still complete a human-written evaluation.</div> : null}<label className="field"><span>Criterion evidence and observations</span><textarea rows={6} placeholder={'Technical depth: add evidence notes or edit the structured AI draft'} {...form.register('scoreLines')}/><small>AI drafts include a 1–5 rubric score, evidence excerpts, and evidence sufficiency by competency. Scores are not hiring decisions.</small></label><label className="field"><span>Strengths</span><textarea rows={2} placeholder="Evidence-backed strengths, one per line" {...form.register('strengths')}/></label><label className="field"><span>Areas to explore</span><textarea rows={2} placeholder="Specific follow-up areas, one per line" {...form.register('improvement_areas')}/></label><label className="field"><span>Summary</span><textarea rows={4} placeholder="Summarize the interview evidence and any open questions…" {...form.register('summary')}/></label><div className="notice">All AI assessments are drafts. Recruiters must verify evidence, edit as needed, and make decisions independently.</div><Button variant="primary" type="submit" disabled={save.isPending || !selectedId} icon={<Save size={15}/>} className="w-full">{save.isPending ? 'Saving…' : 'Save evaluation'}</Button>{selectedId && selectedEvaluation ? <Link className="editor-related-link" to={`/interviews/${selectedId}`}>Review interview conversation <ArrowRight size={14}/></Link> : null}</form></Panel>
    </div>
  </>
}
