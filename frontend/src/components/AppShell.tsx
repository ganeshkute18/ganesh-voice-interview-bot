import { useEffect, useMemo, useState } from 'react'
import { Link, NavLink, Outlet, useLocation, useNavigate } from 'react-router-dom'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import { Bell, ChevronDown, CircleHelp, LogOut, Menu, Moon, Search, Sun, X } from 'lucide-react'
import { api } from '../lib/api'
import { useAIStatus, useCandidates, useInterviews, useJobs } from '../lib/queries'
import { primaryNavigation, utilityNavigation } from '../data/navigation'
import type { Recruiter } from '../types'
import { useToast } from './ui'

export interface AppShellProps { readonly user: Recruiter }

export function AppShell({ user }: AppShellProps) {
  const [mobileNav, setMobileNav] = useState(false)
  const [search, setSearch] = useState('')
  const [searchOpen, setSearchOpen] = useState(false)
  const [menu, setMenu] = useState<'profile' | 'notifications' | null>(null)
  const [dark, setDark] = useState(() => localStorage.getItem('northstar-theme') === 'dark')
  const jobs = useJobs()
  const candidates = useCandidates()
  const interviews = useInterviews()
  const aiStatus = useAIStatus()
  const activeAIProvider = aiStatus.data?.providers[aiStatus.data.provider]
  const client = useQueryClient()
  const navigate = useNavigate()
  const location = useLocation()
  const { notify } = useToast()
  const logout = useMutation({ mutationFn: api.logout, onSuccess: () => { client.clear(); navigate('/login') } })
  const path = location.pathname
  const title = useMemo(() => [...primaryNavigation, ...utilityNavigation].find((item) => item.to === path)?.label ??
    (path.startsWith('/jobs/') ? 'Job details' : path.startsWith('/candidates/') ? 'Candidate profile' : path.startsWith('/interviews/') ? 'Interview details' : 'Recruiter workspace'), [path])

  useEffect(() => { document.documentElement.dataset.theme = dark ? 'dark' : 'light' }, [dark])
  useEffect(() => {
    const shortcut = (event: KeyboardEvent) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault()
        document.querySelector<HTMLInputElement>('.global-search input')?.focus()
      }
    }
    window.addEventListener('keydown', shortcut)
    return () => window.removeEventListener('keydown', shortcut)
  }, [])
  const query = search.trim().toLowerCase()
  const jobMatches = (jobs.data ?? []).filter((job) => `${job.title} ${job.department ?? ''}`.toLowerCase().includes(query)).slice(0, 4)
  const candidateMatches = (candidates.data ?? []).filter((candidate) => `${candidate.name} ${candidate.email ?? ''}`.toLowerCase().includes(query)).slice(0, 4)
  const pendingInterviews = (interviews.data ?? []).filter((interview) => interview.status === 'invited' || interview.status === 'scheduled')

  function toggleTheme() {
    const next = !dark
    setDark(next)
    localStorage.setItem('northstar-theme', next ? 'dark' : 'light')
    document.documentElement.dataset.theme = next ? 'dark' : 'light'
  }

  function goTo(to: string) {
    setSearch('')
    setSearchOpen(false)
    navigate(to)
  }

  return <div className="workspace-shell">
    {mobileNav ? <button className="mobile-scrim" aria-label="Close navigation" onClick={() => setMobileNav(false)} /> : null}
    <aside className={`sidebar ${mobileNav ? 'sidebar-open' : ''}`}>
      <div className="brand-lockup"><div className="brand-mark">N</div><div><div className="brand-name">Northstar</div><div className="brand-caption">Recruiter workspace</div></div><button className="sidebar-close icon-button" onClick={() => setMobileNav(false)} aria-label="Close navigation"><X size={18} /></button></div>
      <div className="workspace-switcher"><div className="workspace-avatar">{user.name.slice(0, 1).toUpperCase()}</div><div className="workspace-copy"><strong>{user.name}'s team</strong><span>Recruiting workspace</span></div><ChevronDown size={15} /></div>
      <div className="nav-label">WORKSPACE</div>
      <nav className="side-nav" aria-label="Main navigation">{primaryNavigation.map((item) => {
        const Icon = item.icon
        return <NavLink key={item.to} to={item.to} end={item.to === '/'} onClick={() => setMobileNav(false)} className={({ isActive }) => `nav-link ${isActive ? 'nav-link-active' : ''}`}><Icon size={18} strokeWidth={1.8} /><span>{item.label}</span></NavLink>
      })}</nav>
      <div className="nav-label nav-label-spaced">PREFERENCES</div>
      <nav className="side-nav">{utilityNavigation.map((item) => {
        const Icon = item.icon
        return <NavLink key={item.to} to={item.to} onClick={() => setMobileNav(false)} className={({ isActive }) => `nav-link ${isActive ? 'nav-link-active' : ''}`}><Icon size={18} strokeWidth={1.8} /><span>{item.label}</span></NavLink>
      })}</nav>
      <div className="sidebar-bottom"><div className="help-card"><div className="help-card-icon"><CircleHelp size={17} /></div><strong>Need a hand?</strong><p>Explore your workspace and interview workflow.</p><button onClick={() => notify('Help resources are coming soon.', 'info')}>Visit help center <span>→</span></button></div>
        <div className="profile-row"><div className="profile-avatar">{user.name.slice(0, 1).toUpperCase()}</div><div className="profile-copy"><strong>{user.name}</strong><span>{user.email}</span></div><button aria-label="Open account menu" className="icon-button profile-more" onClick={() => setMenu(menu === 'profile' ? null : 'profile')}><ChevronDown size={16} /></button></div>
      </div>
    </aside>
    <div className="workspace-main">
      <header className="topbar">
        <div className="topbar-left"><button className="mobile-menu icon-button" onClick={() => setMobileNav(true)} aria-label="Open navigation"><Menu size={19} /></button><div className="topbar-crumb"><span>Workspace</span><span className="crumb-divider">/</span><strong>{title}</strong></div></div>
        <div className="topbar-tools"><div className={`global-search ${searchOpen ? 'global-search-active' : ''}`}><Search size={17} /><input value={search} onFocus={() => setSearchOpen(true)} onChange={(event) => setSearch(event.target.value)} onKeyDown={(event) => { if (event.key === 'Escape') setSearchOpen(false); if (event.key === 'Enter' && query) goTo(`/candidates?q=${encodeURIComponent(search)}`) }} placeholder="Search people, jobs..." aria-label="Search candidates and jobs"/><kbd>⌘ K</kbd>
          {searchOpen && query ? <div className="search-popover">{jobMatches.length || candidateMatches.length ? <>
            {candidateMatches.length ? <><div className="popover-label">Candidates</div>{candidateMatches.map((candidate) => <button key={candidate.id} onMouseDown={(event) => event.preventDefault()} onClick={() => goTo(`/candidates/${candidate.id}`)} className="search-result"><div className="mini-avatar">{candidate.name.slice(0, 1)}</div><div><strong>{candidate.name}</strong><span>{candidate.email || 'Candidate profile'}</span></div></button>)}</> : null}
            {jobMatches.length ? <><div className="popover-label">Jobs</div>{jobMatches.map((job) => <button key={job.id} onMouseDown={(event) => event.preventDefault()} onClick={() => goTo(`/jobs/${job.id}`)} className="search-result"><div className="search-icon">JD</div><div><strong>{job.title}</strong><span>{job.department || 'Open role'}</span></div></button>)}</> : null}
          </> : <div className="search-empty">No matching candidates or jobs.</div>}</div> : null}</div>
          <button className="icon-button theme-toggle" onClick={toggleTheme} aria-label={dark ? 'Switch to light theme' : 'Switch to dark theme'}>{dark ? <Sun size={18} /> : <Moon size={18} />}</button>
          <div className="popover-anchor"><button className="icon-button notification-button" onClick={() => setMenu(menu === 'notifications' ? null : 'notifications')} aria-label="View pending interviews"><Bell size={18} />{pendingInterviews.length ? <span className="notification-dot" /> : null}</button>{menu === 'notifications' ? <div className="popover notification-popover"><div className="popover-head"><strong>Needs attention</strong><span>{pendingInterviews.length}</span></div>{pendingInterviews.length ? pendingInterviews.slice(0, 5).map((interview) => <button key={interview.id} className="notice-row" onClick={() => { setMenu(null); navigate(`/interviews/${interview.id}`) }}><span className="notice-dot"/><span><strong>{interview.status === 'scheduled' ? 'Scheduled interview' : 'Invitation sent'}</strong><small>Interview #{interview.id}</small></span></button>) : <div className="search-empty">You’re all caught up.</div>}</div> : null}</div>
          <div className="popover-anchor"><button className="top-avatar" onClick={() => setMenu(menu === 'profile' ? null : 'profile')} aria-label="Open profile menu">{user.name.slice(0, 1).toUpperCase()}</button>{menu === 'profile' ? <div className="popover profile-popover"><div className="profile-menu-user"><strong>{user.name}</strong><span>{user.email}</span></div><Link to="/settings" onClick={() => setMenu(null)}>Account settings</Link><button className="logout-link" onClick={() => logout.mutate()}><LogOut size={15}/> Sign out</button></div> : null}</div>
        </div>
      </header>
      {aiStatus.isSuccess && !activeAIProvider?.ready ? <div className="notice notice-error ai-service-status" role="status">AI interview service is unavailable. Check provider credentials, model access, and free-tier status. Saved interview answers remain available.</div> : null}
      {aiStatus.isSuccess && activeAIProvider?.ready && activeAIProvider.health !== 'available' ? <div className="notice ai-service-status" role="status">AI provider configuration is ready, but the model health check failed ({activeAIProvider.health}). New AI requests may be temporarily unavailable.</div> : null}
      <main className="page-content"><Outlet /></main>
      <footer className="workspace-footer"><span>Northstar recruiting</span><span>Structured interviews, with people at the center.</span></footer>
    </div>
  </div>
}
