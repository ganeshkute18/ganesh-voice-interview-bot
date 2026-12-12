import {
  BarChart3,
  BriefcaseBusiness,
  ClipboardCheck,
  GitCompareArrows,
  LayoutDashboard,
  Settings2,
  UsersRound,
  Video,
} from 'lucide-react'

export const primaryNavigation = [
  { label: 'Overview', to: '/', icon: LayoutDashboard },
  { label: 'Jobs', to: '/jobs', icon: BriefcaseBusiness },
  { label: 'Candidates', to: '/candidates', icon: UsersRound },
  { label: 'Interviews', to: '/interviews', icon: Video },
  { label: 'Evaluations', to: '/evaluations', icon: ClipboardCheck },
  { label: 'Candidate comparison', to: '/compare', icon: GitCompareArrows },
  { label: 'Reports', to: '/reports', icon: BarChart3 },
] as const

export const utilityNavigation = [
  { label: 'Settings', to: '/settings', icon: Settings2 },
] as const
