import { zodResolver } from '@hookform/resolvers/zod'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { ArrowRight, Check, CircleHelp, LockKeyhole } from 'lucide-react'
import { useForm } from 'react-hook-form'
import { Link, Navigate, useLocation, useNavigate } from 'react-router-dom'
import { z } from 'zod'
import { api } from '../lib/api'
import { keys } from '../lib/queries'
import { Button, useToast } from '../components/ui'

export interface AuthPageProps { readonly mode: 'login' | 'register' }

export function AuthPage({ mode }: AuthPageProps) {
  const isRegister = mode === 'register'
  const navigate = useNavigate()
  const location = useLocation()
  const client = useQueryClient()
  const { notify } = useToast()
  const existing = useQuery({ queryKey: keys.me, queryFn: api.me, retry: false })
  const schema = z.object({
    name: isRegister ? z.string().trim().min(1, 'Enter your name.').max(120) : z.string().optional(),
    email: z.email('Enter a valid work email.'),
    password: z.string().min(isRegister ? 12 : 1, isRegister ? 'Use at least 12 characters.' : 'Enter your password.').max(256),
  })
  type FormValues = z.infer<typeof schema>
  const form = useForm<FormValues>({ resolver: zodResolver(schema), defaultValues: { name: '', email: '', password: '' } })
  const mutation = useMutation({
    mutationFn: (values: FormValues) => isRegister
      ? api.register({ name: values.name ?? '', email: values.email, password: values.password })
      : api.login({ email: values.email, password: values.password }),
    onSuccess: (user) => {
      client.setQueryData(keys.me, user)
      notify(isRegister ? 'Your recruiter workspace is ready.' : `Welcome back, ${user.name.split(' ')[0]}.`)
      navigate((location.state as { from?: string } | null)?.from ?? '/', { replace: true })
    },
  })
  if (existing.data) return <Navigate to="/" replace />

  return <main className="auth-screen"><div className="auth-panel">
    <div className="auth-brand"><div className="brand-mark">N</div><span>Northstar</span></div>
    <div className="auth-heading"><div className="auth-eyebrow">Recruiter workspace</div><h1>{isRegister ? 'Make every interview count.' : 'Welcome back.'}</h1><p>{isRegister ? 'Build a clear, consistent view of every candidate and conversation.' : 'Sign in to continue where your team left off.'}</p></div>
    <form className="form-stack" onSubmit={form.handleSubmit((values) => mutation.mutate(values))} noValidate>
      {isRegister ? <label className="field"><span>Your name</span><input autoComplete="name" placeholder="Jordan Lee" {...form.register('name')} />{form.formState.errors.name ? <small className="field-error">{form.formState.errors.name.message}</small> : null}</label> : null}
      <label className="field"><span>Work email</span><input type="email" autoComplete="email" placeholder="you@company.com" {...form.register('email')} />{form.formState.errors.email ? <small className="field-error">{form.formState.errors.email.message}</small> : null}</label>
      <label className="field"><span>Password</span><input type="password" autoComplete={isRegister ? 'new-password' : 'current-password'} placeholder={isRegister ? 'At least 12 characters' : 'Enter your password'} {...form.register('password')} />{form.formState.errors.password ? <small className="field-error">{form.formState.errors.password.message}</small> : null}</label>
      {mutation.error ? <div className="notice notice-error">{mutation.error.message}</div> : null}
      <Button variant="primary" type="submit" disabled={mutation.isPending} className="auth-submit">{mutation.isPending ? 'Please wait…' : isRegister ? 'Create recruiter account' : 'Sign in'}<ArrowRight size={16}/></Button>
    </form>
    <div className="auth-switch">{isRegister ? 'Already have an account?' : 'New to Northstar?'} <Link to={isRegister ? '/login' : '/register'}>{isRegister ? 'Sign in' : 'Create an account'}</Link></div>
    <div className="auth-assurance"><span><LockKeyhole size={15}/> Secure recruiter sign-in</span><span><CircleHelp size={15}/> Candidate data stays private</span></div>
    <div className="auth-note"><Check size={15}/> Structured interviews. Clearer decisions.</div>
  </div><aside className="auth-aside"><div className="aside-label">A thoughtful hiring process</div><blockquote>“The best interviews feel like conversations, and leave everyone with a clearer picture.”</blockquote><div className="aside-divider"/><div className="aside-caption">One workspace for the moments that matter.</div><div className="aside-footer">NORTHSTAR <span>•</span> RECRUITER WORKSPACE</div></aside></main>
}
