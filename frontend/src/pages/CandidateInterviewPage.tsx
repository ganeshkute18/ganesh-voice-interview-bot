import { zodResolver } from '@hookform/resolvers/zod'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { CheckCircle2, Clock3, LockKeyhole, MessageSquareText, RefreshCw, Send, ShieldCheck, Sparkles, Video } from 'lucide-react'
import { useRef, useState } from 'react'
import { useForm } from 'react-hook-form'
import { useParams } from 'react-router-dom'
import { z } from 'zod'
import { Button, fieldError, LoadingState, useToast } from '../components/ui'
import { api } from '../lib/api'
import { candidateInterviewCanSubmit, candidateInterviewShouldPoll, candidateInterviewView } from '../lib/interviewUi.js'

const responseSchema = z.object({ message: z.string().trim().min(1, 'Write a response before sending.').max(12_000) })
type ResponseValues = z.infer<typeof responseSchema>

function newTurnId() {
  const cryptoApi = globalThis.crypto as Crypto & { randomUUID?: () => string }
  if (cryptoApi.randomUUID) return cryptoApi.randomUUID()
  const values = new Uint8Array(16)
  cryptoApi.getRandomValues(values)
  values[6] = (values[6] & 0x0f) | 0x40
  values[8] = (values[8] & 0x3f) | 0x80
  const hex = [...values].map((value) => value.toString(16).padStart(2, '0')).join('')
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`
}

export function CandidateInterviewPage() {
  const id = Number(useParams().interviewId)
  const [token] = useState(() => new URLSearchParams(window.location.hash.slice(1)).get('token') ?? '')
  const client = useQueryClient()
  const { notify } = useToast()
  const activeTurnId = useRef<string | null>(null)
  const state = useQuery({ queryKey: ['candidate-interview', id], queryFn: () => api.candidateInterview(id, token), enabled: Number.isFinite(id) && token.length > 0, refetchInterval: (query) => candidateInterviewShouldPoll({ hasError: query.state.status === 'error', status: query.state.data?.status }), retry: false })
  const form = useForm<ResponseValues>({ resolver: zodResolver(responseSchema), defaultValues: { message: '' } })
  const refresh = () => client.invalidateQueries({ queryKey: ['candidate-interview', id] })
  const start = useMutation({ mutationFn: () => api.startCandidateInterview(id, token), onSuccess: () => { void refresh(); notify('Interview started.') }, onError: (error) => notify(fieldError(error), 'error') })
  const submit = useMutation({ mutationFn: (values: ResponseValues) => { activeTurnId.current ??= newTurnId(); return api.submitCandidateResponse(id, token, values.message, activeTurnId.current) }, onSuccess: (result) => { activeTurnId.current = null; form.reset(); void refresh(); if (result.next_question_pending) notify('Your response is saved. The next question is delayed; you can retry it below.', 'info') }, onError: (error) => { void refresh(); notify(fieldError(error), 'error') } })
  const retryQuestion = useMutation({ mutationFn: () => api.generateNextQuestion(id, token), onSuccess: () => { void refresh() }, onError: (error) => notify(fieldError(error), 'error') })
  const complete = useMutation({ mutationFn: () => api.completeCandidateInterview(id, token), onSuccess: () => { void refresh(); notify('Your interview is complete.') }, onError: (error) => notify(fieldError(error), 'error') })

  const lastSpeaker = state.data?.turns[state.data.turns.length - 1]?.speaker
  const pageView = candidateInterviewView({ token, loading: state.isPending, hasError: Boolean(state.error), status: state.data?.status, scheduledAt: state.data?.scheduled_at, latestSpeaker: lastSpeaker })
  if (pageView === 'link_incomplete') return <CandidateAccessMessage title="Interview link incomplete" message="Open the full invitation link you received to access this interview."/>
  if (pageView === 'loading') return <div className="candidate-interview-screen"><LoadingState label="Checking your invitation"/></div>
  if (pageView === 'access_error') return <CandidateAccessMessage title="Interview unavailable" message={state.error instanceof Error ? state.error.message : 'This invitation may have expired or been revoked.'}/>
  const interview = state.data!
  const started = interview.status === 'in_progress'
  const completed = interview.status === 'completed'
  const canStart = ['invited', 'scheduled'].includes(interview.status)
  const scheduledAt = interview.scheduled_at ? new Date(interview.scheduled_at) : null
  const beforeScheduledTime = Boolean(scheduledAt && scheduledAt.getTime() > Date.now())
  const latestTurn = interview.turns[interview.turns.length - 1]
  const latestQuestion = latestTurn?.speaker === 'interviewer' ? latestTurn : undefined
  const awaitingQuestion = pageView === 'processing'
  const canSubmitResponse = candidateInterviewCanSubmit({ status: interview.status, latestSpeaker: latestTurn?.speaker, submitPending: submit.isPending, completePending: complete.isPending })
  const answeredQuestion = Math.min(interview.total_question_count, interview.max_questions)

  return <main className="candidate-interview-screen"><header className="candidate-topbar"><div className="brand-lockup"><div className="brand-mark">N</div><div><div className="brand-name">Northstar</div><div className="brand-caption">Interview session</div></div></div><span className="candidate-secure-label"><LockKeyhole size={14}/> Secure invitation</span></header>
    <div className="candidate-interview-content"><div className="candidate-interview-intro"><div className="eyebrow">{interview.job.title}</div><h1>{completed ? 'Thank you for your time.' : `Welcome, ${interview.candidate_name}.`}</h1><p>{completed ? 'Your responses have been saved. You can close this page.' : interview.job.description}</p><div className="candidate-meta"><span><Clock3 size={14}/>{interview.job.interview_duration} minute interview</span>{scheduledAt ? <span><Video size={14}/>{new Intl.DateTimeFormat(undefined, { dateStyle: 'medium', timeStyle: 'short' }).format(scheduledAt)}</span> : null}<span><ShieldCheck size={14}/>Private to this interview</span></div></div>
      {started || completed ? <section className="candidate-progress" aria-label="Interview progress"><div className="candidate-progress-label"><strong>Interview progress</strong><span>{Math.round(interview.progress)}% · {interview.covered_competencies.length} of {interview.total_competencies} focus areas covered</span></div><div className="candidate-progress-track" role="progressbar" aria-valuenow={Math.round(interview.progress)} aria-valuemin={0} aria-valuemax={100} aria-label="Focus areas covered"><div className="candidate-progress-fill" style={{ width: `${Math.min(100, Math.max(0, interview.progress))}%` }}/></div><small>{answeredQuestion} of {interview.max_questions} planned questions</small></section> : null}
      <section className="candidate-conversation-card"><div className="candidate-card-heading"><div><strong>Interview conversation</strong><span>{interview.turns.length} saved {interview.turns.length === 1 ? 'turn' : 'turns'}</span></div><span className={`candidate-status candidate-status-${interview.status}`}>{interview.status.replaceAll('_', ' ')}</span></div>
        {latestQuestion && started ? <div className="candidate-live-question"><div><Sparkles size={16}/><span>Next question</span></div><p>{latestQuestion.message}</p></div> : null}
        {awaitingQuestion ? <div className="candidate-ai-pending" role="status"><span className="candidate-ai-spinner"><RefreshCw size={16}/></span><div><strong>Preparing your next question</strong><span>Your response is saved. The interviewer is considering what you shared.</span></div><Button size="sm" variant="secondary" disabled={retryQuestion.isPending} onClick={() => retryQuestion.mutate()}>{retryQuestion.isPending ? 'Retrying…' : 'Try again'}</Button></div> : null}
        {interview.turns.length ? <div className="candidate-turn-list">{interview.turns.map((turn) => <article key={turn.sequence_number} className={`candidate-turn candidate-turn-${turn.speaker}`}><div className="turn-marker">{turn.speaker === 'candidate' ? interview.candidate_name.slice(0,1).toUpperCase() : 'I'}</div><div className="turn-body"><div className="turn-meta"><strong>{turn.speaker === 'candidate' ? 'You' : 'AI interviewer'}</strong><span>Turn {turn.sequence_number}</span></div><p>{turn.message}</p></div></article>)}</div> : !started ? <div className="candidate-empty-turns"><div className="empty-icon"><MessageSquareText size={18}/></div><strong>Your interview is ready</strong><span>Start when you are ready. The interviewer will ask one question at a time based on the role and your experience.</span></div> : null}
        {completed ? <div className="candidate-complete-banner"><CheckCircle2 size={18}/><div><strong>Interview complete</strong><span>Your responses are saved.</span></div></div> : canStart ? <div className="candidate-start-box"><div><strong>{beforeScheduledTime ? 'Your interview is scheduled' : 'Ready when you are'}</strong><span>{beforeScheduledTime && scheduledAt ? `You can start at ${new Intl.DateTimeFormat(undefined, { dateStyle: 'medium', timeStyle: 'short' }).format(scheduledAt)}.` : 'The AI interviewer will tailor questions to the role and your resume.'}</span></div><Button variant="primary" onClick={() => start.mutate()} disabled={start.isPending || beforeScheduledTime}>{beforeScheduledTime ? 'Not available yet' : start.isPending ? 'Preparing…' : 'Start interview'}</Button></div> : pageView === 'answering' && latestQuestion ? <form className="candidate-response-form" onSubmit={form.handleSubmit((values) => submit.mutate(values))}><label className="field"><span>Your response</span><textarea rows={4} maxLength={12_000} disabled={!canSubmitResponse} placeholder="Take your time and share your experience…" {...form.register('message')}/>{form.formState.errors.message ? <small className="field-error">{form.formState.errors.message.message}</small> : <small>Your response is saved when you send it.</small>}</label><div className="candidate-response-actions"><span>{form.watch('message').length.toLocaleString()} / 12,000</span><Button variant="primary" type="submit" disabled={!canSubmitResponse} icon={<Send size={14}/>}>{submit.isPending ? 'Saving and preparing…' : 'Send response'}</Button><Button type="button" variant="ghost" onClick={() => complete.mutate()} disabled={complete.isPending || submit.isPending}>{complete.isPending ? 'Finishing…' : 'Finish interview'}</Button></div></form> : null}
      </section><div className="candidate-privacy-footnote"><LockKeyhole size={14}/> This page is private to your invitation. Do not share your unique link.</div>
    </div>
  </main>
}

interface CandidateAccessMessageProps { readonly title: string; readonly message: string }
function CandidateAccessMessage({ title, message }: CandidateAccessMessageProps) { return <main className="candidate-access-error"><div className="brand-mark">N</div><div className="empty-icon"><LockKeyhole size={18}/></div><h1>{title}</h1><p>{message}</p><span>If you think this is a mistake, contact the recruiter who shared the invitation.</span></main> }
