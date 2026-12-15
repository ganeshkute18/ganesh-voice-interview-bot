import { zodResolver } from '@hookform/resolvers/zod'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { CheckCircle2, Clock3, Headphones, LockKeyhole, MessageSquareText, Mic, MicOff, RefreshCw, Send, ShieldCheck, Sparkles, Square, Video, Volume2 } from 'lucide-react'
import { useCallback, useEffect, useRef, useState } from 'react'
import { useForm } from 'react-hook-form'
import { useParams } from 'react-router-dom'
import { z } from 'zod'
import { Button, fieldError, LoadingState, Modal, useToast } from '../components/ui'
import { api } from '../lib/api'
import { candidateInterviewCanSubmit, candidateInterviewShouldPoll, candidateInterviewView } from '../lib/interviewUi.js'
import { candidateDraftStorageKey, canTranscribeRecording, formatRecordingDuration, microphoneErrorMessage, selectRecordingMimeType, shouldDiscardRecordingOnHide, shouldPrepareQuestionAudio } from '../lib/voiceUi.js'

const responseSchema = z.object({ message: z.string().trim().min(1, 'Write a response before sending.').max(12_000) })
type ResponseValues = z.infer<typeof responseSchema>
type SubmitValues = ResponseValues & { voiceReceipt?: string | null }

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
  const receiptRef = useRef<string | null>(null)
  const confirmedTranscriptRef = useRef<string | null>(null)
  const recorderRef = useRef<MediaRecorder | null>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const chunksRef = useRef<Blob[]>([])
  const cancelRecordingRef = useRef(false)
  const mountedRef = useRef(true)
  const audioRef = useRef<HTMLAudioElement | null>(null)
  const audioUrlRef = useRef<string | null>(null)
  const recordedAudioUrlRef = useRef<string | null>(null)
  const recordingTimerRef = useRef<number | null>(null)
  const requestedAudioSequenceRef = useRef<number | null>(null)
  const [recording, setRecording] = useState(false)
  const [permissionPending, setPermissionPending] = useState(false)
  const [recordedAudio, setRecordedAudio] = useState<Blob | null>(null)
  const [recordedAudioUrl, setRecordedAudioUrl] = useState<string | null>(null)
  const [voiceMode, setVoiceMode] = useState(false)
  const [selectedLanguage, setSelectedLanguage] = useState('')
  const [audioSequence, setAudioSequence] = useState<number | null>(null)
  const [questionAudioUrl, setQuestionAudioUrl] = useState<string | null>(null)
  const [voiceMessage, setVoiceMessage] = useState('')
  const [voiceStatus, setVoiceStatus] = useState('Text responses are always available.')
  const [microphoneStatus, setMicrophoneStatus] = useState<'untested' | 'testing' | 'ready' | 'unavailable'>('untested')
  const [microphoneDevices, setMicrophoneDevices] = useState<MediaDeviceInfo[]>([])
  const [responseMode, setResponseMode] = useState<'text' | 'voice'>('text')
  const [recordingElapsed, setRecordingElapsed] = useState(0)
  const recordingStartedAtRef = useRef<number | null>(null)
  const recordingIntervalRef = useRef<number | null>(null)
  const [submissionError, setSubmissionError] = useState('')
  const [confirmComplete, setConfirmComplete] = useState(false)
  const [questionSpeaking, setQuestionSpeaking] = useState(false)
  const [questionPaused, setQuestionPaused] = useState(false)
  const state = useQuery({ queryKey: ['candidate-interview', id], queryFn: () => api.candidateInterview(id, token), enabled: Number.isFinite(id) && token.length > 0, refetchInterval: (query) => candidateInterviewShouldPoll({ hasError: query.state.status === 'error', status: query.state.data?.status }), retry: false })
  const voiceConfig = useQuery({ queryKey: ['candidate-voice-config', id], queryFn: () => api.candidateVoiceConfig(id, token), enabled: Number.isFinite(id) && token.length > 0, retry: false })
  const form = useForm<ResponseValues>({ resolver: zodResolver(responseSchema), defaultValues: { message: '' } })
  const messageValue = form.watch('message')
  const refresh = () => client.invalidateQueries({ queryKey: ['candidate-interview', id] })
  useEffect(() => {
    if (!Number.isFinite(id)) return
    const savedDraft = localStorage.getItem(candidateDraftStorageKey(id))
    if (savedDraft) form.setValue('message', savedDraft.slice(0, 12_000), { shouldDirty: true })
  }, [id, form])
  useEffect(() => {
    if (!Number.isFinite(id)) return
    if (messageValue) localStorage.setItem(candidateDraftStorageKey(id), messageValue)
    else localStorage.removeItem(candidateDraftStorageKey(id))
  }, [id, messageValue])
  const clearRecording = useCallback(() => {
    setRecordedAudio(null)
    setRecordedAudioUrl((current) => {
      if (current) URL.revokeObjectURL(current)
      recordedAudioUrlRef.current = null
      return null
    })
  }, [])
  const releaseMicrophone = useCallback(() => {
    streamRef.current?.getTracks().forEach((track) => track.stop())
    streamRef.current = null
  }, [])
  const discardRecording = useCallback(() => {
    cancelRecordingRef.current = true
    const recorder = recorderRef.current
    if (recorder && recorder.state !== 'inactive') recorder.stop()
    setRecording(false)
    if (recordingIntervalRef.current !== null) window.clearInterval(recordingIntervalRef.current)
    recordingIntervalRef.current = null
    recordingStartedAtRef.current = null
    releaseMicrophone()
    clearRecording()
  }, [clearRecording, releaseMicrophone])

  useEffect(() => {
    mountedRef.current = true
    const onVisibilityChange = () => {
      if (shouldDiscardRecordingOnHide({ hidden: document.visibilityState === 'hidden', recording: recorderRef.current?.state === 'recording' })) {
        discardRecording()
        setVoiceMessage('Recording stopped and discarded because the interview page was hidden. Start a new recording or type your answer.')
      }
    }
    document.addEventListener('visibilitychange', onVisibilityChange)
    return () => {
      mountedRef.current = false
      document.removeEventListener('visibilitychange', onVisibilityChange)
      if (recorderRef.current && recorderRef.current.state !== 'inactive') recorderRef.current.stop()
      streamRef.current?.getTracks().forEach((track) => track.stop())
      if (recordingTimerRef.current !== null) window.clearTimeout(recordingTimerRef.current)
      if (recordingIntervalRef.current !== null) window.clearInterval(recordingIntervalRef.current)
      if (audioRef.current) { audioRef.current.pause(); audioRef.current.src = '' }
      if (audioUrlRef.current) URL.revokeObjectURL(audioUrlRef.current)
      if (recordedAudioUrlRef.current) URL.revokeObjectURL(recordedAudioUrlRef.current)
    }
  }, [discardRecording])

  const start = useMutation({ mutationFn: () => api.startCandidateInterview(id, token), onSuccess: () => { void refresh(); notify('Interview started.') }, onError: (error) => notify(fieldError(error), 'error') })
  const submit = useMutation({ mutationFn: (values: SubmitValues) => { activeTurnId.current ??= newTurnId(); return api.submitCandidateResponse(id, token, values.message, activeTurnId.current, values.voiceReceipt) }, onMutate: () => { setSubmissionError(''); cancelQuestionPlayback() }, onSuccess: (result) => { activeTurnId.current = null; receiptRef.current = null; confirmedTranscriptRef.current = null; form.reset(); localStorage.removeItem(candidateDraftStorageKey(id)); clearRecording(); setSubmissionError(''); void refresh(); if (result.next_question_pending) notify('Your response is saved. The next question is delayed; you can retry it below.', 'info') }, onError: (error) => { const message = fieldError(error); setSubmissionError(message); void refresh(); notify(message, 'error') } })
  const retryQuestion = useMutation({ mutationFn: () => api.generateNextQuestion(id, token), onSuccess: () => { void refresh() }, onError: (error) => notify(fieldError(error), 'error') })
  const complete = useMutation({ mutationFn: () => api.completeCandidateInterview(id, token), onMutate: () => { discardRecording(); cancelQuestionPlayback() }, onSuccess: () => { setQuestionSpeaking(false); void refresh(); notify('Your interview is complete.') }, onError: (error) => notify(fieldError(error), 'error') })
  const transcribe = useMutation({ mutationFn: async () => {
    if (!recordedAudio) throw new Error('Record a response before requesting transcription.')
    const language = selectedLanguage || voiceConfig.data?.default_language || 'en'
    return api.transcribeCandidateAudio(id, token, recordedAudio, language)
  }, onSuccess: (result) => {
    form.setValue('message', result.transcript, { shouldDirty: true, shouldValidate: true })
    confirmedTranscriptRef.current = result.transcript
    receiptRef.current = result.voice_receipt
    clearRecording()
    setVoiceStatus(`Transcription ready · ${Math.round(result.duration_seconds)} seconds · review it before sending.`)
    setVoiceMessage('')
  }, onError: (error) => { setVoiceStatus('Transcription failed. Your recording is still available to retry, or you can type your response.'); setVoiceMessage(fieldError(error)) } })
  const speech = useMutation({ mutationFn: (sequence: number) => api.candidateQuestionAudio(id, token, sequence), onSuccess: (audio, sequence) => {
    const url = URL.createObjectURL(audio)
    if (audioUrlRef.current) URL.revokeObjectURL(audioUrlRef.current)
    audioUrlRef.current = url
    setAudioSequence(sequence)
    setQuestionAudioUrl(url)
  }, onError: (error) => { setQuestionSpeaking(false); setVoiceMessage(`${fieldError(error)} Read the question below or continue by text.`) } })

  const lastTurn = state.data?.turns.at(-1)
  const latestQuestion = lastTurn?.speaker === 'interviewer' ? lastTurn : undefined
  function requestQuestionAudio(sequence: number) {
    if (audioRef.current) { audioRef.current.pause(); audioRef.current.currentTime = 0 }
    requestedAudioSequenceRef.current = sequence
    speech.mutate(sequence)
  }
  useEffect(() => {
    if (!latestQuestion || !shouldPrepareQuestionAudio({ voiceMode, sequence: latestQuestion.sequence_number, requestedSequence: requestedAudioSequenceRef.current, enabled: Boolean(voiceConfig.data?.speech_playback_enabled), pending: speech.isPending })) return
    requestQuestionAudio(latestQuestion.sequence_number)
  }, [voiceMode, latestQuestion?.sequence_number, voiceConfig.data?.speech_playback_enabled, speech.isPending])
  useEffect(() => {
    if (!voiceMode || !questionAudioUrl || audioSequence !== latestQuestion?.sequence_number || !audioRef.current) return
    void audioRef.current.play().catch(() => setVoiceMessage('Playback was blocked by the browser. Press Play to hear the question.'))
  }, [voiceMode, questionAudioUrl, audioSequence, latestQuestion?.sequence_number])

  const pageView = candidateInterviewView({ token, loading: state.isPending, hasError: Boolean(state.error), status: state.data?.status, scheduledAt: state.data?.scheduled_at, latestSpeaker: lastTurn?.speaker })
  if (pageView === 'link_incomplete') return <CandidateAccessMessage title="Interview link incomplete" message="Open the full invitation link you received to access this interview."/>
  if (pageView === 'loading') return <div className="candidate-interview-screen"><LoadingState label="Checking your invitation"/></div>
  if (pageView === 'access_error') return <CandidateAccessMessage title="Interview unavailable" message={state.error instanceof Error ? state.error.message : 'This invitation may have expired or been revoked.'}/>
  const interview = state.data!
  const started = interview.status === 'in_progress'
  const completed = interview.status === 'completed'
  const canStart = ['invited', 'scheduled'].includes(interview.status)
  const scheduledAt = interview.scheduled_at ? new Date(interview.scheduled_at) : null
  const beforeScheduledTime = Boolean(scheduledAt && scheduledAt.getTime() > Date.now())
  const awaitingQuestion = pageView === 'processing'
  const canSubmitResponse = candidateInterviewCanSubmit({ status: interview.status, latestSpeaker: lastTurn?.speaker, submitPending: submit.isPending, completePending: complete.isPending || transcribe.isPending })
  const answeredQuestion = Math.min(interview.total_question_count, interview.max_questions)
  const supportsRecording = Boolean((voiceConfig.isPending || voiceConfig.data?.recording_enabled) && 'mediaDevices' in navigator && 'MediaRecorder' in window)
  const hasTranscript = Boolean(confirmedTranscriptRef.current && confirmedTranscriptRef.current === messageValue)
  const canTranscribe = canTranscribeRecording({ recordingReady: Boolean(recordedAudio), pending: transcribe.isPending || submit.isPending, canSubmit: canSubmitResponse })

  async function beginRecording() {
    if (recording || permissionPending || transcribe.isPending || submit.isPending || recordedAudio) return
    if (!navigator.mediaDevices?.getUserMedia || !globalThis.MediaRecorder) {
      setVoiceMessage('This browser does not support audio recording. Continue by typing your response.')
      return
    }
    try {
      setPermissionPending(true)
      cancelQuestionPlayback()
      setVoiceMessage('')
      setVoiceStatus('Waiting for microphone permission…')
      const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true } })
      if (!mountedRef.current || document.visibilityState === 'hidden') {
        stream.getTracks().forEach((track) => track.stop())
        if (mountedRef.current) {
          setVoiceStatus('Microphone setup stopped because the interview page was hidden. You can try again or use text.')
          setVoiceMessage('The microphone was not started.')
        }
        return
      }
      streamRef.current = stream
      const mimeType = selectRecordingMimeType(['audio/webm;codecs=opus', 'audio/webm', 'audio/ogg;codecs=opus', 'audio/mp4'].filter((type) => MediaRecorder.isTypeSupported(type)))
      const recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined)
      recorderRef.current = recorder
      chunksRef.current = []
      cancelRecordingRef.current = false
      recorder.ondataavailable = (event) => { if (event.data.size > 0) chunksRef.current.push(event.data) }
      recorder.onstart = () => {
        if (!mountedRef.current) return
        setRecording(true)
        setVoiceStatus('Listening to your response. Stop when you are ready to review it.')
      }
      recorder.onerror = () => {
        releaseMicrophone()
        if (mountedRef.current) { setRecording(false); setVoiceStatus('Microphone recording failed. You can type your response instead.'); setVoiceMessage('The recording device stopped unexpectedly.') }
      }
      recorder.onstop = () => {
        if (recordingTimerRef.current !== null) window.clearTimeout(recordingTimerRef.current)
        recordingTimerRef.current = null
        releaseMicrophone()
        if (!mountedRef.current) return
        setRecording(false)
        if (cancelRecordingRef.current) return
        const audio = new Blob(chunksRef.current, { type: recorder.mimeType || mimeType || 'audio/webm' })
        if (!audio.size) { setVoiceStatus('No audio was captured. Check your microphone and try again.'); return }
        const maxBytes = voiceConfig.data?.max_audio_bytes ?? 5 * 1024 * 1024
        if (audio.size > maxBytes) { setVoiceStatus('This recording is too large. Record a shorter response or use text.'); return }
        clearRecording()
        setRecordedAudio(audio)
        const url = URL.createObjectURL(audio)
        recordedAudioUrlRef.current = url
        setRecordedAudioUrl(url)
        setVoiceStatus('Recording ready. Review it, then request a transcript to send or edit.')
      }
      stream.getAudioTracks().forEach((track) => { track.onended = () => { if (recorder.state === 'recording') { cancelRecordingRef.current = true; recorder.stop(); setRecording(false); setVoiceMessage('The microphone disconnected. Your partial recording was discarded; you can try again or type.'); setVoiceStatus('Microphone unavailable.') } } })
      recorder.start(250)
      recordingStartedAtRef.current = Date.now()
      setRecordingElapsed(0)
      if (recordingIntervalRef.current !== null) window.clearInterval(recordingIntervalRef.current)
      recordingIntervalRef.current = window.setInterval(() => {
        if (recordingStartedAtRef.current !== null) setRecordingElapsed(Math.floor((Date.now() - recordingStartedAtRef.current) / 1000))
      }, 250)
      const durationLimit = voiceConfig.data?.max_audio_seconds ?? 90
      recordingTimerRef.current = window.setTimeout(() => {
        if (recorderRef.current === recorder && recorder.state === 'recording') {
          recorder.stop()
          setRecording(false)
          if (recordingIntervalRef.current !== null) window.clearInterval(recordingIntervalRef.current)
          recordingIntervalRef.current = null
          setVoiceMessage(`Recording reached the ${durationLimit} second limit. Review it before choosing whether to transcribe.`)
        }
      }, Math.max(250, (durationLimit - 0.25) * 1000))
    } catch (error) {
      releaseMicrophone()
      setVoiceStatus('Microphone permission or device is unavailable. You can continue by typing your response.')
      setVoiceMessage(microphoneErrorMessage(error instanceof DOMException ? error.name : ''))
    } finally {
      if (mountedRef.current) setPermissionPending(false)
    }
  }

  function stopRecording() {
    if (recorderRef.current?.state === 'recording') {
      recorderRef.current.stop()
      setRecording(false)
      if (recordingIntervalRef.current !== null) window.clearInterval(recordingIntervalRef.current)
      recordingIntervalRef.current = null
      recordingStartedAtRef.current = null
    }
  }

  async function testMicrophone() {
    if (!navigator.mediaDevices?.getUserMedia) {
      setMicrophoneStatus('unavailable')
      setVoiceMessage('This browser cannot access a microphone. You can continue with text.')
      return
    }
    setMicrophoneStatus('testing')
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
      stream.getTracks().forEach((track) => track.stop())
      if (navigator.mediaDevices.enumerateDevices) {
        const devices = await navigator.mediaDevices.enumerateDevices()
        setMicrophoneDevices(devices.filter((device) => device.kind === 'audioinput'))
      }
      setMicrophoneStatus('ready')
      setVoiceMessage('Microphone check passed. You can continue with voice or text.')
    } catch (error) {
      setMicrophoneStatus('unavailable')
      setVoiceMessage(microphoneErrorMessage(error instanceof DOMException ? error.name : ''))
    }
  }

  function cancelQuestionPlayback() {
    audioRef.current?.pause()
    if (audioRef.current) audioRef.current.currentTime = 0
    setQuestionSpeaking(false)
    setQuestionPaused(false)
  }

  function sendResponse(values: ResponseValues) {
    const voiceReceipt = hasTranscript ? receiptRef.current : null
    if (!hasTranscript && confirmedTranscriptRef.current) {
      receiptRef.current = null
      confirmedTranscriptRef.current = null
    }
    submit.mutate({ ...values, voiceReceipt })
  }

  return <main className="candidate-interview-screen"><header className="candidate-topbar"><div className="brand-lockup"><div className="brand-mark">N</div><div><div className="brand-name">Northstar</div><div className="brand-caption">Interview session</div></div></div><span className="candidate-secure-label"><LockKeyhole size={14}/> Secure invitation</span></header>
    <div className="candidate-interview-content"><div className="candidate-interview-intro"><div className="eyebrow">{interview.job.title}</div><h1>{completed ? 'Thank you for your time.' : `Welcome, ${interview.candidate_name}.`}</h1><p>{completed ? 'Your responses have been saved. You can close this page.' : interview.job.description}</p><div className="candidate-meta"><span><Clock3 size={14}/>{interview.job.interview_duration} minute interview</span>{scheduledAt ? <span><Video size={14}/>{new Intl.DateTimeFormat(undefined, { dateStyle: 'medium', timeStyle: 'short' }).format(scheduledAt)}</span> : null}<span><ShieldCheck size={14}/>Private to this interview</span></div></div>
      {started || completed ? <section className="candidate-progress" aria-label="Interview progress"><div className="candidate-progress-label"><strong>Interview progress</strong><span>{Math.round(interview.progress)}% · {interview.covered_competencies.length} of {interview.total_competencies} focus areas covered</span></div><div className="candidate-progress-track" role="progressbar" aria-valuenow={Math.round(interview.progress)} aria-valuemin={0} aria-valuemax={100} aria-label="Focus areas covered"><div className="candidate-progress-fill" style={{ width: `${Math.min(100, Math.max(0, interview.progress))}%` }}/></div><small>{answeredQuestion} of {interview.max_questions} planned questions</small></section> : null}
      <section className="candidate-conversation-card"><div className="candidate-card-heading"><div><strong>Interview conversation</strong><span>{interview.turns.length} saved {interview.turns.length === 1 ? 'turn' : 'turns'}</span></div><span className={`candidate-status candidate-status-${interview.status}`}>{interview.status.replaceAll('_', ' ')}</span></div>
        {latestQuestion && (started || completed) ? <div className="candidate-live-question"><div><Sparkles size={16}/><span>AI interviewer · Question {interview.total_question_count}</span></div><p>{latestQuestion.message}</p><div className="candidate-audio-tools"><Button size="sm" variant={voiceMode ? 'primary' : 'secondary'} disabled={!voiceConfig.data?.speech_playback_enabled || speech.isPending} icon={<Volume2 size={14}/>} onClick={() => { setVoiceMode(true); if (audioSequence === latestQuestion.sequence_number && audioRef.current) void audioRef.current.play().catch(() => setVoiceMessage('Playback was blocked by the browser. Press Play in the audio controls.')); else if (!speech.isPending) requestQuestionAudio(latestQuestion.sequence_number) }}>{speech.isPending ? 'Preparing audio…' : audioSequence === latestQuestion.sequence_number ? 'Replay question' : 'Hear question'}</Button>{questionSpeaking ? <Button size="sm" variant="ghost" icon={<Square size={13}/>} onClick={cancelQuestionPlayback}>Stop playback</Button> : null}</div>{voiceConfig.isError ? <small className="candidate-voice-note">Speech playback is unavailable. Read the question and continue with text.</small> : null}</div> : null}
        {awaitingQuestion ? <div className="candidate-ai-pending" role="status"><span className="candidate-ai-spinner"><RefreshCw size={16}/></span><div><strong>Preparing your next question</strong><span>Your response is saved. The interviewer is considering what you shared.</span></div><Button size="sm" variant="secondary" disabled={retryQuestion.isPending} onClick={() => retryQuestion.mutate()}>{retryQuestion.isPending ? 'Retrying…' : 'Try again'}</Button></div> : null}
        {interview.turns.length ? <div className="candidate-turn-list">{interview.turns.map((turn) => <article key={turn.sequence_number} className={`candidate-turn candidate-turn-${turn.speaker}`}><div className="turn-marker">{turn.speaker === 'candidate' ? interview.candidate_name.slice(0,1).toUpperCase() : 'I'}</div><div className="turn-body"><div className="turn-meta"><strong>{turn.speaker === 'candidate' ? 'You' : 'AI interviewer'}</strong><span>Turn {turn.sequence_number}</span></div><p>{turn.message}</p></div></article>)}</div> : !started ? <div className="candidate-empty-turns"><div className="empty-icon"><MessageSquareText size={18}/></div><strong>Your interview is ready</strong><span>Start when you are ready. The interviewer will ask one question at a time based on the role and your experience.</span></div> : null}
        {completed ? <div className="candidate-complete-banner"><CheckCircle2 size={18}/><div><strong>Interview complete</strong><span>Your responses are saved.</span></div></div> : canStart ? <div className="candidate-start-box candidate-preparation"><div><strong>{beforeScheduledTime ? 'Your interview is scheduled' : 'Before you begin'}</strong><span>{beforeScheduledTime && scheduledAt ? `You can start at ${new Intl.DateTimeFormat(undefined, { dateStyle: 'medium', timeStyle: 'short' }).format(scheduledAt)}.` : 'The AI interviewer will tailor questions to this role and your submitted resume.'}</span><span>Answer by microphone or text. Each answer is saved before the next question is generated.</span><span>Privacy: raw audio is not retained. Voice audio is transcribed only; submitted answers and interview history remain available for this interview.</span>{interview.privacy ? <span>Processing: {interview.privacy.text_answers_processed_by} for text/AI; {interview.privacy.voice_audio_processed_by} for voice when enabled.</span> : null}{microphoneStatus !== 'untested' ? <span role="status">{microphoneStatus === 'testing' ? 'Checking microphone…' : microphoneStatus === 'ready' ? 'Microphone check passed.' : 'Microphone unavailable; text responses remain available.'}</span> : null}{microphoneDevices.length ? <span role="status">{microphoneDevices.length} audio input device{microphoneDevices.length === 1 ? '' : 's'} available.</span> : null}</div><div className="candidate-start-actions">{supportsRecording ? <Button variant="secondary" icon={<Mic size={14}/>} onClick={() => void testMicrophone()} disabled={microphoneStatus === 'testing'}>{microphoneStatus === 'testing' ? 'Checking…' : microphoneStatus === 'ready' ? 'Test again' : 'Test microphone'}</Button> : null}<Button variant="primary" onClick={() => start.mutate()} disabled={start.isPending || beforeScheduledTime}>{beforeScheduledTime ? 'Not available yet' : start.isPending ? 'Preparing…' : 'Start interview'}</Button></div></div> : null}
        {pageView === 'answering' && latestQuestion ? <>
          <section className="candidate-voice-room" aria-label="Voice interview controls">
            <div className="candidate-voice-status" role="status"><span className={`candidate-voice-indicator ${recording ? 'is-recording' : questionSpeaking ? 'is-speaking' : ''}`}/><div><strong>{voiceConfig.isPending ? 'Initializing voice room' : permissionPending ? 'Waiting for microphone permission' : recording ? 'Listening to your response' : questionSpeaking ? 'AI interviewer is speaking' : questionPaused ? 'Question playback paused' : transcribe.isPending ? 'Transcribing your recording' : submit.isPending ? 'Saving your response' : speech.isPending ? 'Preparing question audio' : 'Voice room ready'}</strong><span>{voiceStatus}</span></div></div>
            <div className="candidate-response-mode" role="group" aria-label="Response mode"><Button type="button" size="sm" variant={responseMode === 'text' ? 'primary' : 'secondary'} onClick={() => setResponseMode('text')}>Text answer</Button><Button type="button" size="sm" variant={responseMode === 'voice' ? 'primary' : 'secondary'} icon={<Mic size={13}/>} onClick={() => setResponseMode('voice')} disabled={!supportsRecording}>Voice answer</Button></div>
            <div className="candidate-voice-actions">
              {responseMode === 'voice' ? <>
                {voiceConfig.data && voiceConfig.data.supported_languages.length > 1 ? <label className="candidate-language-select"><span>Spoken response language</span><select value={selectedLanguage || voiceConfig.data.default_language} onChange={(event) => setSelectedLanguage(event.target.value)} aria-label="Spoken response language">{voiceConfig.data.supported_languages.map((language) => <option key={language} value={language}>{language.toUpperCase()}</option>)}</select></label> : null}
                {supportsRecording ? recording ? <><span aria-live="polite" className="candidate-recording-ready">Recording {formatRecordingDuration(recordingElapsed)}</span><Button type="button" variant="danger" icon={<Square size={14}/>} onClick={stopRecording}>Stop recording</Button></> : <Button type="button" variant="secondary" icon={<Mic size={14}/>} disabled={recording || permissionPending || transcribe.isPending || submit.isPending || Boolean(recordedAudio) || !canSubmitResponse} onClick={() => void beginRecording()}>{permissionPending ? 'Waiting for permission…' : 'Record response'}</Button> : <Button type="button" variant="secondary" disabled icon={<MicOff size={14}/>}>Recording unavailable</Button>}
                {recordedAudio ? <><span className="candidate-recording-ready"><CheckCircle2 size={14}/> Recording ready</span><Button type="button" size="sm" variant="ghost" onClick={discardRecording}>Discard</Button><Button type="button" size="sm" variant="primary" disabled={!canTranscribe} onClick={() => transcribe.mutate()}>{transcribe.isPending ? 'Transcribing…' : 'Transcribe recording'}</Button></> : null}
                {recordedAudioUrl ? <audio className="candidate-recording-preview" controls src={recordedAudioUrl} aria-label="Review your recording before transcription"/> : null}
              </> : <small className="candidate-voice-note">Text mode is fully supported. Switch to voice only if you choose to record an answer.</small>}
              {voiceConfig.data?.speech_playback_enabled && !voiceMode ? <Button type="button" size="sm" variant="ghost" icon={<Headphones size={14}/>} onClick={() => { setVoiceMode(true); if (latestQuestion && !speech.isPending) requestQuestionAudio(latestQuestion.sequence_number) }}>Enable voice mode</Button> : null}
            </div>
            <div className="candidate-privacy-note"><ShieldCheck size={13}/> Audio is sent for transcription only and discarded after processing. No recording is retained.</div>
            {voiceMessage ? <div className="candidate-voice-error" role="status">{voiceMessage}</div> : null}
          </section>
          <form className="candidate-response-form" onSubmit={form.handleSubmit(sendResponse)}><label className="field"><span>{hasTranscript ? 'Recognized response · review or edit before sending' : 'Your response'}</span><textarea rows={4} maxLength={12_000} disabled={!canSubmitResponse} placeholder="Speak using the microphone or type your response…" {...form.register('message')}/>{form.formState.errors.message ? <small className="field-error">{form.formState.errors.message.message}</small> : <small>{hasTranscript ? 'Edited transcripts are submitted as text. Your response is saved when sent.' : 'You can answer by voice or type. Your draft stays on this page and on this browser if it is interrupted.'}</small>}</label>{submissionError ? <div className="candidate-voice-error" role="alert">{submissionError} Your answer remains in the text box; retry when the connection or AI service is available.</div> : null}<div className="candidate-response-actions"><span>{messageValue.length.toLocaleString()} / 12,000</span><Button variant="primary" type="submit" disabled={!canSubmitResponse} icon={<Send size={14}/>} >{submit.isPending ? 'Saving and preparing…' : submissionError ? 'Retry answer' : hasTranscript ? 'Send transcript' : 'Send response'}</Button><Button type="button" variant="ghost" onClick={() => setConfirmComplete(true)} disabled={complete.isPending || submit.isPending || transcribe.isPending}>{complete.isPending ? 'Finishing…' : 'Finish interview'}</Button></div></form>
        </> : null}
        {questionAudioUrl && audioSequence === latestQuestion?.sequence_number ? <audio ref={audioRef} className="candidate-question-audio" src={questionAudioUrl} controls preload="none" aria-label="AI interviewer question audio" onPlay={() => { setQuestionSpeaking(true); setQuestionPaused(false) }} onPause={(event) => { setQuestionSpeaking(false); setQuestionPaused(event.currentTarget.currentTime > 0 && !event.currentTarget.ended) }} onEnded={() => { setQuestionSpeaking(false); setQuestionPaused(false) }}/> : null}
      </section>
      <Modal open={confirmComplete} title="Finish this interview?" description="Submitted answers cannot be edited after the interview is completed. Any answer still in the text box must be sent before finishing." onClose={() => setConfirmComplete(false)}><div className="form-actions"><Button onClick={() => setConfirmComplete(false)}>Continue interview</Button><Button variant="primary" disabled={complete.isPending} onClick={() => { setConfirmComplete(false); complete.mutate() }}>{complete.isPending ? 'Finishing…' : 'Finish interview'}</Button></div></Modal>
      <div className="candidate-privacy-footnote"><LockKeyhole size={14}/> This page is private to your invitation. Do not share your unique link.</div>
    </div>
  </main>
}

interface CandidateAccessMessageProps { readonly title: string; readonly message: string }
function CandidateAccessMessage({ title, message }: CandidateAccessMessageProps) { return <main className="candidate-access-error"><div className="brand-mark">N</div><div className="empty-icon"><LockKeyhole size={18}/></div><h1>{title}</h1><p>{message}</p><span>If you think this is a mistake, contact the recruiter who shared the invitation.</span></main> }
