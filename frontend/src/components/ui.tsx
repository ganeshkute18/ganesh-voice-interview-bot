import { AlertCircle, Check, Info, LoaderCircle, X } from 'lucide-react'
import { createContext, useCallback, useContext, useEffect, useState, type ButtonHTMLAttributes, type ReactNode } from 'react'

type ButtonVariant = 'primary' | 'secondary' | 'ghost' | 'danger'
export interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  readonly variant?: ButtonVariant
  readonly size?: 'sm' | 'md'
  readonly icon?: ReactNode
}
const variants: Record<ButtonVariant, string> = {
  primary: 'btn-primary', secondary: 'btn-secondary', ghost: 'btn-ghost', danger: 'btn-danger',
}
export function Button({ variant = 'secondary', size = 'md', icon, className = '', children, ...props }: ButtonProps) {
  return <button className={`btn ${variants[variant]} ${size === 'sm' ? 'btn-sm' : ''} ${className}`} {...props}>{icon}{children}</button>
}

export interface BadgeProps { readonly tone?: 'neutral' | 'blue' | 'green' | 'amber' | 'red'; readonly children: ReactNode }
export function Badge({ tone = 'neutral', children }: BadgeProps) { return <span className={`badge badge-${tone}`}>{children}</span> }

export interface PageHeaderProps { readonly eyebrow?: string; readonly title: string; readonly description?: string; readonly actions?: ReactNode; readonly breadcrumbs?: string[] }
export function PageHeader({ eyebrow, title, description, actions, breadcrumbs }: PageHeaderProps) {
  return <div className="page-header">
    <div className="min-w-0">
      {breadcrumbs?.length ? <div className="breadcrumbs">{breadcrumbs.join(' / ')}</div> : null}
      {eyebrow ? <div className="eyebrow">{eyebrow}</div> : null}
      <h1>{title}</h1>
      {description ? <p>{description}</p> : null}
    </div>
    {actions ? <div className="page-actions">{actions}</div> : null}
  </div>
}

export interface PanelProps { readonly children: ReactNode; readonly className?: string; readonly title?: string; readonly description?: string; readonly action?: ReactNode }
export function Panel({ children, className = '', title, description, action }: PanelProps) {
  return <section className={`panel ${className}`}>
    {title || description || action ? <div className="panel-head"><div>{title ? <h2>{title}</h2> : null}{description ? <p>{description}</p> : null}</div>{action}</div> : null}
    {children}
  </section>
}

export interface EmptyStateProps { readonly icon?: ReactNode; readonly title: string; readonly description: string; readonly action?: ReactNode }
export function EmptyState({ icon, title, description, action }: EmptyStateProps) {
  return <div className="empty-state">{icon ? <div className="empty-icon">{icon}</div> : null}<h3>{title}</h3><p>{description}</p>{action ? <div className="mt-4">{action}</div> : null}</div>
}

export interface LoadingStateProps { readonly label?: string }
export function LoadingState({ label = 'Loading your workspace' }: LoadingStateProps) { return <div className="loading-state"><LoaderCircle className="animate-spin" size={20} />{label}</div> }

export interface ModalProps { readonly open: boolean; readonly title: string; readonly description?: string; readonly children: ReactNode; readonly onClose: () => void; readonly wide?: boolean }
export function Modal({ open, title, description, children, onClose, wide = false }: ModalProps) {
  useEffect(() => {
    if (!open) return
    const closeOnEscape = (event: KeyboardEvent) => { if (event.key === 'Escape') onClose() }
    window.addEventListener('keydown', closeOnEscape)
    document.body.style.overflow = 'hidden'
    return () => { window.removeEventListener('keydown', closeOnEscape); document.body.style.overflow = '' }
  }, [open, onClose])
  if (!open) return null
  return <div className="modal-backdrop" onMouseDown={(event) => { if (event.target === event.currentTarget) onClose() }}>
    <section aria-modal="true" role="dialog" aria-labelledby="modal-title" className={`modal ${wide ? 'modal-wide' : ''}`}>
      <div className="modal-heading"><div><h2 id="modal-title">{title}</h2>{description ? <p>{description}</p> : null}</div><button className="icon-button" aria-label="Close dialog" onClick={onClose}><X size={18} /></button></div>
      {children}
    </section>
  </div>
}

type ToastTone = 'success' | 'error' | 'info'
interface ToastItem { id: number; tone: ToastTone; message: string }
interface ToastContextValue { notify: (message: string, tone?: ToastTone) => void }
const ToastContext = createContext<ToastContextValue | null>(null)
export interface ToastProviderProps { readonly children: ReactNode }
export function ToastProvider({ children }: ToastProviderProps) {
  const [items, setItems] = useState<ToastItem[]>([])
  const notify = useCallback((message: string, tone: ToastTone = 'success') => {
    const id = Date.now() + Math.random()
    setItems((current) => [...current, { id, tone, message }])
    window.setTimeout(() => setItems((current) => current.filter((item) => item.id !== id)), 4200)
  }, [])
  const icon = { success: <Check size={16} />, error: <AlertCircle size={16} />, info: <Info size={16} /> }
  return <ToastContext.Provider value={{ notify }}>{children}<div className="toast-stack" aria-live="polite">{items.map((item) => <div key={item.id} className={`toast toast-${item.tone}`}>{icon[item.tone]}<span>{item.message}</span><button aria-label="Dismiss notification" onClick={() => setItems((list) => list.filter((entry) => entry.id !== item.id))}><X size={15} /></button></div>)}</div></ToastContext.Provider>
}
export function useToast() {
  const context = useContext(ToastContext)
  if (!context) throw new Error('useToast must be used inside ToastProvider')
  return context
}

export function fieldError(error: unknown): string { return error instanceof Error ? error.message : 'Something went wrong.' }
