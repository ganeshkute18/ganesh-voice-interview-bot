import { zodResolver } from '@hookform/resolvers/zod'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { CheckCircle2, Clock3, LockKeyhole, MessageSquareText, Send, ShieldCheck, Video } from 'lucide-react'
import { useState } from 'react'
import { useForm } from 'react-hook-form'
import { useParams } from 'react-router-dom'
import { z } from 'zod'
import { Button, fieldError, LoadingState, useToast } from '../components/ui'
import { api } from '../lib/api'

const responseSchema = z.object({ message: z.string().trim().min(1, 'Write a response before sending.').max(12_000) })
type ResponseValues = z.infer<typeof responseSchema>

export function CandidateInterviewPage() {
  const id = Number(useParams().interviewId)
  const [token] = useState(() => new URLSearchParams(window.location.hash.slice(1)).get('token') ?? '')
  const client = useQueryClient()
  const { notify } = useToast()
  const state = useQuery({ queryKey: ['candidate-interview', id], queryFn: () => api.candidateInterview(id, token), enabled: Number.isFinite(id) && token.length > 0, refetchInterval: (query) => query.state.status === 'error' || query.state.data?.status === 'completed' ? false : 15_000, retry: false })
  const form = useForm<ResponseValues>({ resolver: zodResolver(responseSchema), defaultValues: { message: '' } })
  const refresh = () => client.invalidateQueries({ queryKey: ['candidate-interview', id] })
  const start = useMutation({ mutationFn: () => api.startCandidateInterview(id, token), onSuccess: () => { void refresh(); notify('Interview started.') }, onError: (error) => notify(fieldError(error), 'error') })
  const submit = useMutation({ mutationFn: (values: ResponseValues) => api.submitCandidateResponse(id, token, values.message), onSuccess: () => { form.reset(); void refresh() }, onError: (error) => notify(fieldError(error), 'error') })
  const complete = useMutation({ mutationFn: () => api.completeCandidateInterview(id, token), onSuccess: () => { void refresh(); notify('Your interview is complete.') }, onError: (error) => notify(fieldError(error), 'error') })

  if (!token) return <CandidateAccessMessage title="Interview link incomplete" message="Open the full invitation link you received to access this interview."/>
  if (state.isPending) return <div className="candidate-interview-screen"><LoadingState label="Checking your invitation"/></div>
  if (state.error) return <CandidateAccessMessage title="Interview unavailable" message={state.error instanceof Error ? state.error.message : 'This invitation may have expired or been revoked.'}/>
  const interview = state.data!
  const started = interview.status === 'in_progress'
  const completed = interview.status === 'completed'
  const canStart = ['invited', 'scheduled', 'in_progress'].includes(interview.status)
  const scheduledAt = interview.scheduled_at ? new Date(interview.scheduled_at) : null
  const beforeScheduledTime = Boolean(scheduledAt && scheduledAt.getTime() > Date.now())
  const latestQuestion = [...interview.turns].reverse().find((turn) => turn.speaker === 'interviewer')
  return <main className="candidate-interview-screen"><header className="candidate-topbar"><div className="brand-lockup"><div className="brand-mark">N</div><div><div className="brand-name">Northstar</div><div className="brand-caption">Interview session</div></div></div><span className="candidate-secure-label"><LockKeyhole size={14}/> Secure invitation</span></header>
    <div className="candidate-interview-content"><div className="candidate-interview-intro"><div className="eyebrow">{interview.job.title}</div><h1>{completed ? 'Thank you for your time.' : `Welcome, ${interview.candidate_name}.`}</h1><p>{completed ? 'Your responses have been saved. You can close this page.' : 'This is your interview space. Your answers are saved to this interview as you send them.'}</p><div className="candidate-meta"><span><Clock3 size={14}/>{interview.job.interview_duration} minute interview</span>{interview.scheduled_at ? <span><Video size={14}/>{new Intl.DateTimeFormat(undefined, { dateStyle: 'medium', timeStyle: 'short' }).format(new Date(interview.scheduled_at))}</span> : null}<span><ShieldCheck size={14}/>Private to this interview</span></div></div>
      <section className="candidate-conversation-card"><div className="candidate-card-heading"><div><strong>Interview conversation</strong><span>{interview.turns.length} saved {interview.turns.length === 1 ? 'turn' : 'turns'}</span></div><span className={`candidate-status candidate-status-${interview.status}`}>{interview.status.replaceAll('_', ' ')}</span></div>
        {interview.turns.length ? <div className="candidate-turn-list">{interview.turns.map((turn) => <article key={turn.sequence_number} className={`candidate-turn candidate-turn-${turn.speaker}`}><div className="turn-marker">{turn.speaker === 'candidate' ? interview.candidate_name.slice(0,1).toUpperCase() : 'I'}</div><div className="turn-body"><div className="turn-meta"><strong>{turn.speaker === 'candidate' ? 'You' : 'Interviewer'}</strong><span>Turn {turn.sequence_number}</span></div><p>{turn.message}</p></div></article>)}</div> : <div className="candidate-empty-turns"><div className="empty-icon"><MessageSquareText size={18}/></div><strong>No question has been added yet</strong><span>Your interviewer will add questions to this conversation.</span></div>}
        {completed ? <div className="candidate-complete-banner"><CheckCircle2 size={18}/><div><strong>Interview complete</strong><span>Your responses are saved.</span></div></div> : canStart && !started ? <div className="candidate-start-box"><div><strong>{beforeScheduledTime ? 'Your interview is scheduled' : 'Ready when you are'}</strong><span>{beforeScheduledTime && scheduledAt ? `You can start at ${new Intl.DateTimeFormat(undefined, { dateStyle: 'medium', timeStyle: 'short' }).format(scheduledAt)}.` : 'You can resume this session if you need to leave and return before the invitation expires.'}</span></div><Button variant="primary" onClick={() => start.mutate()} disabled={start.isPending || beforeScheduledTime}>{beforeScheduledTime ? 'Not available yet' : start.isPending ? 'Starting…' : 'Start interview'}</Button></div> : <form className="candidate-response-form" onSubmit={form.handleSubmit((values) => submit.mutate(values))}><label className="field"><span>{latestQuestion ? 'Your response' : 'Add your response'}</span><textarea rows={4} maxLength={12_000} disabled={submit.isPending || complete.isPending} placeholder={latestQuestion ? 'Take your time and share your experience…' : 'Write your response here…'} {...form.register('message')}/>{form.formState.errors.message ? <small className="field-error">{form.formState.errors.message.message}</small> : <small>Your response is saved when you send it.</small>}</label><div className="candidate-response-actions"><span>{form.watch('message').length.toLocaleString()} / 12,000</span><Button variant="primary" type="submit" disabled={submit.isPending || complete.isPending} icon={<Send size={14}/>}>{submit.isPending ? 'Sending…' : 'Send response'}</Button><Button type="button" variant="ghost" onClick={() => complete.mutate()} disabled={complete.isPending || submit.isPending}>{complete.isPending ? 'Finishing…' : 'Finish interview'}</Button></div></form>}
      </section><div className="candidate-privacy-footnote"><LockKeyhole size={14}/> This page is private to your invitation. Do not share your unique link.</div>
    </div>
  </main>
}

interface CandidateAccessMessageProps { readonly title: string; readonly message: string }
function CandidateAccessMessage({ title, message }: CandidateAccessMessageProps) { return <main className="candidate-access-error"><div className="brand-mark">N</div><div className="empty-icon"><LockKeyhole size={18}/></div><h1>{title}</h1><p>{message}</p><span>If you think this is a mistake, contact the recruiter who shared the invitation.</span></main> }
