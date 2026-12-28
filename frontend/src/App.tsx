import { useCallback, useEffect, useRef, useState, type FormEvent } from 'react'
import type { Session } from '@supabase/supabase-js'
import {
  ArrowDown,
  ArrowLeft,
  ArrowRight,
  AudioLines,
  Check,
  ChevronDown,
  CircleHelp,
  Clock3,
  FileText,
  Headphones,
  LoaderCircle,
  LogOut,
  Mic,
  Play,
  RefreshCw,
  RotateCcw,
  Send,
  Settings2,
  Sparkles,
  Square,
  Upload,
  WifiOff,
  X,
} from 'lucide-react'
import { Orb } from '@/components/ui/thinking-orbs'
import { isSupabaseConfigured, supabase } from './lib/supabase'

const API = (import.meta.env.VITE_API_URL ?? 'http://127.0.0.1:8000').trim().replace(/\/+$/, '')
let authAccessToken: string | null = null

type Profile = {
  id: string
  candidate_name: string
  headline: string
  summary: string
  years_experience: number
  target_role: string
  role_level?: string
  missing_fields?: string[]
  technical_skills: {
    all_skills: string[]
    languages: string[]
    frameworks: string[]
    databases_and_infra: string[]
    concepts_and_domains: string[]
  }
  projects: {
    name: string
    description: string
    tech_stack: string[]
    impact: string
  }[]
  work_experience: {
    company: string
    role: string
    duration: string
    highlights: string[]
  }[]
  areas_of_expertise: string[]
  jd_alignment: {
    match_score: number
    matched_skills: string[]
    missing_or_stretch_skills: string[]
    focus_areas: string[]
    tailored_strategy: string
  }
}

type Turn = {
  turn_id: string
  speaker: 'interviewer' | 'candidate'
  round_type: string
  interviewer_name?: string
  text: string
  adaptation_type?: string
  delivery_metrics?: { word_count: number; filler_rate_pct: number }
  quick_eval?: Record<string, number>
}

type Interview = {
  id: string
  status: string
  profile: Profile
  rounds: {
    round_type: string
    title: string
    interviewer_name: string
    completed: boolean
  }[]
  current_round_index: number
  turns: Turn[]
  report?: any
}

type VoiceState = 'idle' | 'connecting' | 'live' | 'error'
type WsState = 'connected' | 'reconnecting' | 'disconnected'

async function api<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers)
  if (authAccessToken && !headers.has('Authorization')) {
    headers.set('Authorization', `Bearer ${authAccessToken}`)
  }
  const response = await fetch(`${API}${path}`, { ...init, headers })
  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`
    try {
      const body = await response.json()
      if (typeof body.detail === 'string') {
        detail = body.detail
      } else if (Array.isArray(body.detail) && body.detail[0]?.msg) {
        detail = body.detail[0].msg
      }
    } catch {
      // Ignore JSON parse errors on non-JSON error responses
    }
    throw new Error(detail)
  }
  return response.json()
}

function cx(...v: (string | false | undefined)[]) {
  return v.filter(Boolean).join(' ')
}

export default function App() {
  const [authReady, setAuthReady] = useState(!isSupabaseConfigured)
  const [authSession, setAuthSession] = useState<Session | null>(null)
  const [authMode, setAuthMode] = useState<'signin' | 'signup'>('signin')
  const [authEmail, setAuthEmail] = useState('')
  const [authPassword, setAuthPassword] = useState('')
  const [authBusy, setAuthBusy] = useState(false)
  const [authError, setAuthError] = useState('')
  const [authNotice, setAuthNotice] = useState('')

  const [view, setView] = useState<'setup' | 'interview' | 'report'>('setup')
  const [role, setRole] = useState(() => localStorage.getItem('interview-role') || 'Software Engineer')
  const [roleLevel, setRoleLevel] = useState<'intern' | 'junior' | 'mid' | 'senior' | 'staff'>(
    () => (localStorage.getItem('interview-role-level') as 'intern' | 'junior' | 'mid' | 'senior' | 'staff') || 'mid'
  )
  const [jd, setJd] = useState(() => localStorage.getItem('interview-jd') || '')
  const [resumeText, setResumeText] = useState(() => localStorage.getItem('interview-resume') || '')
  const [file, setFile] = useState<File | null>(null)
  const [profile, setProfile] = useState<Profile | null>(null)
  const [interview, setInterview] = useState<Interview | null>(null)
  const [answer, setAnswer] = useState('')
  const [pendingAnswer, setPendingAnswer] = useState('')
  const [busy, setBusy] = useState(false)
  const [sending, setSending] = useState(false)
  const [error, setError] = useState('')
  const [voice, setVoice] = useState<VoiceState>('idle')
  const [voiceMessage, setVoiceMessage] = useState('')
  const [voiceStatus, setVoiceStatus] = useState<any>(null)
  const [wsState, setWsState] = useState<WsState>('disconnected')
  const [mode, setMode] = useState<'voice' | 'text'>('voice')
  const [showSettings, setShowSettings] = useState(false)
  const [voiceConfig, setVoiceConfig] = useState({
    http_url: 'http://127.0.0.1:7860',
    ws_url: 'ws://127.0.0.1:7860/ws/agent',
    agent_id: 'interview',
    api_key: '',
  })
  const [configSaved, setConfigSaved] = useState(false)
  const [assistantLive, setAssistantLive] = useState('')
  const [partial, setPartial] = useState('')
  const [showHelp, setShowHelp] = useState(false)

  const pcRef = useRef<RTCPeerConnection | null>(null)
  const localStreamRef = useRef<MediaStream | null>(null)
  const gatewaySession = useRef<{ session_id: string; session_token: string } | null>(null)
  const scrollRef = useRef<HTMLDivElement>(null)
  const fileRef = useRef<HTMLInputElement>(null)
  const remoteAudioRef = useRef<HTMLAudioElement>(null)
  const completedRef = useRef(false)
  const prevAuthUserIdRef = useRef<string | null>(null)
  const pendingTurnIdRef = useRef<string | null>(null)
  const activeInterviewIdRef = useRef<string | null>(null)

  useEffect(() => {
    activeInterviewIdRef.current = interview?.id ?? null
  }, [interview?.id])

  const refreshVoiceStatus = useCallback(async () => {
    try {
      const next = await api('/api/voice/status')
      setVoiceStatus(next)
    } catch {
      setVoiceStatus({ gateway_reachable: false, connected: false, registered: false })
    }
  }, [])

  const stopVoice = useCallback(async () => {
    try {
      if (gatewaySession.current) {
        await api(
          `/api/voice/sessions/${gatewaySession.current.session_id}?session_token=${encodeURIComponent(
            gatewaySession.current.session_token
          )}`,
          { method: 'DELETE' }
        )
      }
    } catch {
      // Best-effort cleanup on gateway
    }
    pcRef.current?.close()
    localStreamRef.current?.getTracks().forEach((t) => t.stop())
    if (remoteAudioRef.current) remoteAudioRef.current.srcObject = null
    pcRef.current = null
    localStreamRef.current = null
    gatewaySession.current = null
    setVoice('idle')
    setVoiceMessage('Voice session ended')
  }, [])

  const clearUserWorkspaceState = useCallback(() => {
    void stopVoice()
    localStorage.removeItem('interview-session-id')
    localStorage.removeItem('interview-resume')
    localStorage.removeItem('interview-jd')
    completedRef.current = false
    pendingTurnIdRef.current = null
    activeInterviewIdRef.current = null
    setInterview(null)
    setProfile(null)
    setResumeText('')
    setFile(null)
    setJd('')
    if (fileRef.current) fileRef.current.value = ''
    setAnswer('')
    setPendingAnswer('')
    setAssistantLive('')
    setPartial('')
    setError('')
    setAuthPassword('')
    setView('setup')
  }, [stopVoice])

  // Sync Supabase auth session when configured
  useEffect(() => {
    if (!supabase) {
      authAccessToken = null
      setAuthReady(true)
      return
    }
    let active = true
    supabase.auth
      .getSession()
      .then(({ data }) => {
        if (!active) return
        const nextUserId = data.session?.user?.id ?? null
        prevAuthUserIdRef.current = nextUserId
        authAccessToken = data.session?.access_token ?? null
        setAuthSession(data.session ?? null)
        setAuthReady(true)
      })
      .catch(() => {
        if (active) setAuthReady(true)
      })
    const {
      data: { subscription },
    } = supabase.auth.onAuthStateChange((_event, nextSession) => {
      const nextUserId = nextSession?.user?.id ?? null
      const prevUserId = prevAuthUserIdRef.current
      if (!nextSession || (prevUserId && nextUserId !== prevUserId)) {
        clearUserWorkspaceState()
      }
      prevAuthUserIdRef.current = nextUserId
      authAccessToken = nextSession?.access_token ?? null
      setAuthSession(nextSession ?? null)
      setAuthReady(true)
    })
    return () => {
      active = false
      subscription.unsubscribe()
    }
  }, [clearUserWorkspaceState])

  // Poll voice status on mount and every 15s when tab is visible
  useEffect(() => {
    refreshVoiceStatus()
    const timer = window.setInterval(() => {
      if (document.visibilityState === 'visible') {
        refreshVoiceStatus()
      }
    }, 15000)
    const onVisibility = () => {
      if (document.visibilityState === 'visible') {
        refreshVoiceStatus()
      }
    }
    document.addEventListener('visibilitychange', onVisibility)
    return () => {
      window.clearInterval(timer)
      document.removeEventListener('visibilitychange', onVisibility)
    }
  }, [refreshVoiceStatus])

  // Close popovers on Escape
  useEffect(() => {
    if (!showSettings && !showHelp) return
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setShowSettings(false)
        setShowHelp(false)
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [showSettings, showHelp])

  useEffect(() => {
    localStorage.setItem('interview-role', role)
    localStorage.setItem('interview-role-level', roleLevel)
    localStorage.setItem('interview-jd', jd)
    localStorage.setItem('interview-resume', resumeText)
  }, [role, roleLevel, jd, resumeText])

  // Restore saved interview session on mount
  const authUserId = authSession?.user?.id ?? null
  useEffect(() => {
    if (!authReady || (isSupabaseConfigured && !authUserId)) return
    const savedInterviewId = localStorage.getItem('interview-session-id')
    if (!savedInterviewId) return
    api<Interview>(`/api/interviews/${savedInterviewId}`)
      .then((next) => {
        setInterview(next)
        if (next.profile) setProfile(next.profile)
        setView(next.status === 'completed' ? 'report' : 'interview')
      })
      .catch(() => localStorage.removeItem('interview-session-id'))
  }, [authReady, authUserId])

  useEffect(() => {
    if (interview?.id && interview.status !== 'completed') {
      localStorage.setItem('interview-session-id', interview.id)
    }
  }, [interview?.id, interview?.status])

  useEffect(() => {
    if (view !== 'interview' || mode === 'text') {
      if (voice === 'live' || voice === 'connecting' || voice === 'error') {
        stopVoice()
      }
    }
  }, [view, mode, voice, stopVoice])

  useEffect(() => {
    scrollRef.current?.scrollTo({
      top: scrollRef.current.scrollHeight,
      behavior: window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth',
    })
  }, [interview?.turns.length, assistantLive, partial, pendingAnswer])

  // Resilient WebSocket connection with exponential backoff reconnect & keepalive ping
  useEffect(() => {
    const interviewId = interview?.id
    if (!interviewId) {
      setWsState('disconnected')
      return
    }

    let closed = false
    let ws: WebSocket | null = null
    let endTimer: number | undefined
    let reconnectTimer: number | undefined
    let pingTimer: number | undefined
    let reconnectDelay = 1000
    let hasConnectedOnce = false

    const finishCompleted = () => {
      if (endTimer) window.clearTimeout(endTimer)
      localStorage.removeItem('interview-session-id')
      stopVoice().finally(() => {
        setVoiceMessage('Interview completed')
        setView('report')
      })
    }

    const connect = async () => {
      if (closed) return
      const wsOrigin = API
        ? API.replace(/^http/, 'ws')
        : `${window.location.protocol === 'https:' ? 'wss:' : 'ws:'}//${window.location.host}`
      const wsBase = `${wsOrigin}/api/interviews/${interviewId}/events`
      let wsUrl = wsBase
      if (authAccessToken) {
        try {
          const { ticket } = await api<{ ticket: string }>('/api/auth/ws-ticket', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ interview_id: interviewId }),
          })
          if (closed) return
          wsUrl = `${wsBase}?ticket=${encodeURIComponent(ticket)}`
        } catch (err) {
          if (closed) return
          const msg = err instanceof Error ? err.message : ''
          if (/^(401|403|404)\b/.test(msg)) {
            setWsState('disconnected')
            return
          }
          setWsState('reconnecting')
          reconnectTimer = window.setTimeout(() => {
            reconnectDelay = Math.min(15000, reconnectDelay * 2)
            void connect()
          }, reconnectDelay)
          return
        }
      }
      const socket = new WebSocket(wsUrl)
      ws = socket

      let opened = false
      socket.onopen = () => {
        if (closed) {
          socket.close()
          return
        }
        opened = true
        const wasReconnecting = hasConnectedOnce
        hasConnectedOnce = true
        reconnectDelay = 1000
        setWsState('connected')

        if (wasReconnecting) {
          api<Interview>(`/api/interviews/${interviewId}`)
            .then((next) => {
              setInterview(next)
              if (next.status === 'completed') {
                completedRef.current = true
              }
            })
            .catch(() => {})
        }

        pingTimer = window.setInterval(() => {
          if (socket.readyState === WebSocket.OPEN) {
            try {
              socket.send('ping')
            } catch {
              // Handled by onclose
            }
          }
        }, 25000)
      }

      socket.onmessage = (e) => {
        try {
          const msg = JSON.parse(e.data)
          if (msg.type === 'pong') return
          if (msg.type === 'transcript.partial') setPartial(msg.text)
          if (msg.type === 'transcript.final') setPartial('')
          if (msg.type === 'interviewer.chunk') {
            setAssistantLive((s) => (s ? `${s} ${msg.text}` : msg.text))
          }
          if (msg.type === 'user.interrupted') {
            setAssistantLive('')
            api<Interview>(`/api/interviews/${interviewId}`)
              .then(setInterview)
              .catch(() => {})
          }
          if (msg.type === 'turn.completed' && msg.session) {
            setAssistantLive('')
            setPartial('')
            setPendingAnswer('')
            setInterview(msg.session)
          }
          if (msg.type === 'interviewer.final') {
            setAssistantLive('')
            setPartial('')
            api<Interview>(`/api/interviews/${interviewId}`)
              .then((next) => {
                setInterview(next)
                if (next.status === 'completed') {
                  completedRef.current = true
                }
              })
              .catch(() => {})
          }
          if (msg.type === 'playback.finished' && completedRef.current) {
            finishCompleted()
          }
          if (msg.type === 'voice.session' && msg.connected === false) {
            api<Interview>(`/api/interviews/${interviewId}`)
              .then((next) => {
                setInterview(next)
                if (next.status === 'completed') {
                  completedRef.current = true
                  endTimer = window.setTimeout(finishCompleted, 2500)
                } else {
                  stopVoice()
                }
              })
              .catch(() => stopVoice())
          }
        } catch {
          // Ignore malformed server frames
        }
      }

      socket.onclose = (event) => {
        if (pingTimer) {
          window.clearInterval(pingTimer)
          pingTimer = undefined
        }
        if (closed) return
        if (event.code === 4401 || event.code === 4403 || event.code === 4404 || event.code === 4429) {
          setWsState('disconnected')
          return
        }
        const scheduleReconnect = () => {
          if (closed) return
          setWsState('reconnecting')
          reconnectTimer = window.setTimeout(() => {
            reconnectDelay = Math.min(15000, reconnectDelay * 2)
            connect()
          }, reconnectDelay)
        }
        // Browsers surface pre-accept HTTP 401/403/404 handshake rejections as close code 1006.
        if (!opened && event.code === 1006) {
          const probeHeaders = new Headers()
          if (authAccessToken) probeHeaders.set('Authorization', `Bearer ${authAccessToken}`)
          fetch(`${API}/api/interviews/${interviewId}`, { headers: probeHeaders })
            .then((res) => {
              if (closed) return
              if (res.status === 401 || res.status === 403 || res.status === 404) {
                setWsState('disconnected')
                return
              }
              scheduleReconnect()
            })
            .catch(() => scheduleReconnect())
          return
        }
        scheduleReconnect()
      }

      socket.onerror = () => {
        // onclose will trigger reconnect backoff
      }
    }

    connect()

    return () => {
      closed = true
      if (endTimer) window.clearTimeout(endTimer)
      if (reconnectTimer) window.clearTimeout(reconnectTimer)
      if (pingTimer) window.clearInterval(pingTimer)
      if (ws) ws.close()
    }
  }, [interview?.id, stopVoice, authSession?.access_token])

  useEffect(
    () => () => {
      pcRef.current?.close()
      localStreamRef.current?.getTracks().forEach((t) => t.stop())
    },
    []
  )

  const pickFile = (f: File | undefined) => {
    if (!f) return
    if (!/\.(pdf|docx|txt|md)$/i.test(f.name)) {
      setError('Choose a PDF, DOCX, TXT, or Markdown resume.')
      return
    }
    if (f.size > 10 * 1024 * 1024) {
      setError('This resume is larger than 10 MB. Choose a smaller file.')
      return
    }
    setFile(f)
    setError('')
  }

  async function resetInterview() {
    activeInterviewIdRef.current = null
    pendingTurnIdRef.current = null
    await stopVoice()
    localStorage.removeItem('interview-session-id')
    completedRef.current = false
    setInterview(null)
    setAnswer('')
    setPendingAnswer('')
    setAssistantLive('')
    setPartial('')
    setVoiceMessage('')
    setError('')
    setView('setup')
  }

  async function analyze() {
    if (!file && resumeText.trim().length < 20) {
      setError('Add at least 20 characters of resume text or choose a resume file.')
      return
    }
    setBusy(true)
    setError('')
    try {
      let result: Profile
      if (file) {
        const data = new FormData()
        data.append('file', file)
        data.append('target_role', role)
        data.append('role_level', roleLevel)
        data.append('job_description', jd)
        result = await api('/api/profiles/upload', { method: 'POST', body: data })
      } else {
        result = await api('/api/profiles/analyze', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            resume_text: resumeText,
            target_role: role,
            role_level: roleLevel,
            job_description: jd,
          }),
        })
      }
      setProfile(result)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Could not analyze resume')
    } finally {
      setBusy(false)
    }
  }

  async function startInterview() {
    if (!profile) return
    setBusy(true)
    setError('')
    completedRef.current = false
    await stopVoice()
    try {
      const session = await api<Interview>('/api/interviews', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ profile_id: profile.id }),
      })
      setInterview(session)
      setAnswer('')
      setPendingAnswer('')
      setAssistantLive('')
      setPartial('')
      setView('interview')
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Could not start interview')
    } finally {
      setBusy(false)
    }
  }

  async function sendAnswer() {
    if (!interview || !answer.trim() || sending || busy) return
    const requestInterviewId = interview.id
    const text = answer.trim()
    setAnswer('')
    setPendingAnswer(text)
    setSending(true)
    const clientTurnId =
      pendingTurnIdRef.current ||
      (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
        ? `turn-${crypto.randomUUID().slice(0, 12)}`
        : `turn-${Date.now()}-${Math.random().toString(16).slice(2, 8)}`)
    pendingTurnIdRef.current = clientTurnId
    setError('')
    try {
      const result = await api<any>(`/api/interviews/${requestInterviewId}/turn`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text, client_turn_id: clientTurnId }),
      })
      if (activeInterviewIdRef.current !== requestInterviewId) return
      pendingTurnIdRef.current = null
      setPendingAnswer('')
      setInterview(result.session)
      if (result.session.status === 'completed') {
        localStorage.removeItem('interview-session-id')
        stopVoice().finally(() => setView('report'))
      }
    } catch (e) {
      if (activeInterviewIdRef.current !== requestInterviewId) return
      // Reconcile with server before restoring draft so an acknowledged turn is not duplicated
      let acknowledged = false
      try {
        const latest = await api<Interview>(`/api/interviews/${requestInterviewId}`)
        if (activeInterviewIdRef.current !== requestInterviewId) return
        if (latest.turns.some((t) => t.speaker === 'candidate' && t.turn_id === clientTurnId)) {
          acknowledged = true
          pendingTurnIdRef.current = null
          setPendingAnswer('')
          setInterview(latest)
          if (latest.status === 'completed') {
            localStorage.removeItem('interview-session-id')
            stopVoice().finally(() => setView('report'))
          }
        }
      } catch {
        // Reconciliation failed; restore draft while keeping clientTurnId for safe retry
      }
      if (activeInterviewIdRef.current !== requestInterviewId) return
      if (!acknowledged) {
        setAnswer(text)
        setPendingAnswer('')
        setError(e instanceof Error ? e.message : 'Could not send response')
      }
    } finally {
      if (activeInterviewIdRef.current === requestInterviewId || activeInterviewIdRef.current === null) {
        setSending(false)
      }
    }
  }

  async function startVoice() {
    if (!interview) return
    setVoice('connecting')
    setVoiceMessage('Requesting microphone access…')
    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error('Microphone access requires localhost or a secure HTTPS connection.')
      }
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
      localStreamRef.current = stream
      const gateway = await api<any>('/api/voice/sessions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ interview_id: interview.id }),
      })
      gatewaySession.current = gateway
      const pc = new RTCPeerConnection()
      pcRef.current = pc
      stream.getTracks().forEach((track) => pc.addTrack(track, stream))
      pc.ontrack = (e) => {
        if (remoteAudioRef.current) remoteAudioRef.current.srcObject = e.streams[0]
      }
      pc.onconnectionstatechange = () => {
        if (pc.connectionState === 'connected') {
          setVoice('live')
          setVoiceMessage('You’re connected. Take your time with each answer.')
        }
        if (['failed', 'disconnected', 'closed'].includes(pc.connectionState)) {
          if (completedRef.current) {
            localStorage.removeItem('interview-session-id')
            stopVoice().finally(() => {
              setVoiceMessage('Interview completed')
              setView('report')
            })
          } else if (pc.connectionState !== 'closed') {
            setVoice('error')
            setVoiceMessage('Voice connection was interrupted. Reconnect or switch to text.')
          }
        }
      }
      const offer = await pc.createOffer()
      await pc.setLocalDescription(offer)
      await new Promise<void>((resolve, reject) => {
        if (pc.iceGatheringState === 'complete') {
          resolve()
        } else {
          const timer = window.setTimeout(() => reject(new Error('ICE negotiation timed out')), 12000)
          pc.onicegatheringstatechange = () => {
            if (pc.iceGatheringState === 'complete') {
              clearTimeout(timer)
              resolve()
            }
          }
        }
      })
      const answerSdp = await api<any>('/api/voice/offer', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          session_id: gateway.session_id,
          session_token: gateway.session_token,
          sdp: pc.localDescription?.sdp,
          type: pc.localDescription?.type,
        }),
      })
      await pc.setRemoteDescription({ type: answerSdp.type || 'answer', sdp: answerSdp.sdp })
      setVoiceMessage('Connecting to your interviewer…')
    } catch (e) {
      if (gatewaySession.current) {
        api(
          `/api/voice/sessions/${gatewaySession.current.session_id}?session_token=${encodeURIComponent(
            gatewaySession.current.session_token
          )}`,
          { method: 'DELETE' }
        ).catch(() => {})
      }
      pcRef.current?.close()
      localStreamRef.current?.getTracks().forEach((t) => t.stop())
      pcRef.current = null
      localStreamRef.current = null
      gatewaySession.current = null
      setVoice('error')
      const msg = e instanceof Error ? e.message : 'Could not start voice interview'
      setVoiceMessage(msg)
      setError(msg)
    }
  }

  async function openReport() {
    if (!interview) return
    if (interview.status === 'completed' && interview.report) {
      setView('report')
      return
    }
    setBusy(true)
    setError('')
    try {
      const report = await api<any>(`/api/interviews/${interview.id}/report`, { method: 'POST' })
      setInterview({ ...interview, report })
      setView('report')
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Report is not ready')
    } finally {
      setBusy(false)
    }
  }

  async function openVoiceSettings() {
    setShowSettings((v) => !v)
    setConfigSaved(false)
    try {
      const config = await api<any>('/api/voice/settings')
      setVoiceConfig((v) => ({ ...v, ...config, api_key: '' }))
    } catch {
      // Keep current local values
    }
  }

  async function saveVoiceSettings() {
    setBusy(true)
    setError('')
    try {
      await api('/api/voice/config', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(voiceConfig),
      })
      setVoiceConfig((v) => ({ ...v, api_key: '' }))
      await refreshVoiceStatus()
      setConfigSaved(true)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Could not update gateway settings')
    } finally {
      setBusy(false)
    }
  }

  async function handleAuthSubmit(e: FormEvent) {
    e.preventDefault()
    if (!supabase) return
    setAuthBusy(true)
    setAuthError('')
    setAuthNotice('')
    try {
      if (authMode === 'signin') {
        const { error: signInError } = await supabase.auth.signInWithPassword({
          email: authEmail.trim(),
          password: authPassword,
        })
        if (signInError) throw signInError
        setAuthPassword('')
      } else {
        const { data, error: signUpError } = await supabase.auth.signUp({
          email: authEmail.trim(),
          password: authPassword,
        })
        if (signUpError) throw signUpError
        setAuthPassword('')
        if (!data.session) {
          setAuthNotice('Check your email for a confirmation link to finish creating your account.')
        }
      }
    } catch (err) {
      setAuthError(err instanceof Error ? err.message : 'Authentication failed')
    } finally {
      setAuthBusy(false)
    }
  }

  async function handleGithubAuth() {
    if (!supabase) return
    setAuthBusy(true)
    setAuthError('')
    setAuthNotice('')
    try {
      const { error: oauthError } = await supabase.auth.signInWithOAuth({
        provider: 'github',
        options: { redirectTo: window.location.origin },
      })
      if (oauthError) throw oauthError
    } catch (err) {
      setAuthError(err instanceof Error ? err.message : 'GitHub sign-in failed')
      setAuthBusy(false)
    }
  }

  async function handleSignOut() {
    await stopVoice()
    if (supabase) {
      const { error: signOutError } = await supabase.auth.signOut()
      if (signOutError) {
        const { error: localErr } = await supabase.auth.signOut({ scope: 'local' })
        if (localErr) {
          setError(signOutError.message || 'Sign out failed. Please try again.')
          return
        }
      }
    }
    clearUserWorkspaceState()
    prevAuthUserIdRef.current = null
    authAccessToken = null
    setAuthSession(null)
  }

  const activeRound = interview?.rounds[interview.current_round_index]
  const candidateTurnCount = interview?.turns.filter((t) => t.speaker === 'candidate').length || 0
  const allTurns = interview?.turns || []
  const liveVoices = voiceStatus?.registered

  if (isSupabaseConfigured && !authReady) {
    return (
      <div className="auth-shell">
        <div className="auth-card auth-loading">
          <LoaderCircle size={22} className="spin" />
          <span>Checking session…</span>
        </div>
      </div>
    )
  }

  if (isSupabaseConfigured && !authSession) {
    return (
      <div className="auth-shell">
        <div className="auth-card">
          <div className="auth-brand">
            <span className="brand-mark auth-brand-mark" aria-hidden="true">
              <AudioLines size={21} />
            </span>
            <div>
              <h1>Interview Studio</h1>
              <p>Sign in to practice interviews and save your assessment reports.</p>
            </div>
          </div>

          <div className="auth-tabs" role="tablist" aria-label="Authentication mode">
            <button
              type="button"
              role="tab"
              aria-selected={authMode === 'signin'}
              className={cx('auth-tab', authMode === 'signin' && 'active')}
              onClick={() => {
                setAuthMode('signin')
                setAuthError('')
                setAuthNotice('')
              }}
            >
              Sign in
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={authMode === 'signup'}
              className={cx('auth-tab', authMode === 'signup' && 'active')}
              onClick={() => {
                setAuthMode('signup')
                setAuthError('')
                setAuthNotice('')
              }}
            >
              Sign up
            </button>
          </div>

          {authError && (
            <div className="auth-banner auth-banner-error" role="alert">
              {authError}
            </div>
          )}
          {authNotice && (
            <div className="auth-banner auth-banner-info" role="status">
              {authNotice}
            </div>
          )}

          <form className="auth-form" onSubmit={handleAuthSubmit}>
            <label className="field-label" htmlFor="auth-email">
              Email
            </label>
            <input
              id="auth-email"
              type="email"
              className="text-field"
              autoComplete="email"
              required
              placeholder="you@company.com"
              value={authEmail}
              onChange={(e) => setAuthEmail(e.target.value)}
            />

            <label className="field-label field-label-gap" htmlFor="auth-password">
              Password
            </label>
            <input
              id="auth-password"
              type="password"
              className="text-field"
              autoComplete={authMode === 'signin' ? 'current-password' : 'new-password'}
              required
              minLength={6}
              placeholder="••••••••"
              value={authPassword}
              onChange={(e) => setAuthPassword(e.target.value)}
            />

            <button
              type="submit"
              className="button button-primary auth-submit"
              disabled={authBusy}
            >
              {authBusy ? <LoaderCircle size={16} className="spin" /> : null}
              {authMode === 'signin' ? 'Sign in' : 'Create account'}
            </button>
          </form>

          <div className="divider-label">
            <span>or</span>
          </div>

          <button
            type="button"
            className="button button-quiet auth-oauth-btn"
            disabled={authBusy}
            onClick={handleGithubAuth}
          >
            Continue with GitHub
          </button>
        </div>
      </div>
    )
  }

  return (
    <div className="app-shell">
      <audio ref={remoteAudioRef} autoPlay aria-label="Interviewer audio" />
      <aside className="rail">
        <button className="brand-mark" aria-label="Interview Studio home" onClick={() => setView('setup')}>
          <span className="brand-glyph">
            <AudioLines size={21} />
          </span>
        </button>
        <div className="rail-rule" />
        <button
          className={cx('rail-item', view === 'setup' && 'selected')}
          title="Prepare"
          aria-label="Prepare"
          onClick={() => setView('setup')}
        >
          <FileText size={19} />
        </button>
        <button
          className={cx('rail-item', view === 'interview' && 'selected')}
          title="Interview"
          aria-label="Interview"
          disabled={!interview}
          onClick={() => {
            if (interview) setView('interview')
          }}
        >
          <Mic size={19} />
        </button>
        <button
          className={cx('rail-item', view === 'report' && 'selected')}
          title="Assessment"
          aria-label="Assessment"
          disabled={!interview}
          onClick={() => interview && openReport()}
        >
          <Sparkles size={19} />
        </button>
        <div className="rail-spacer" />
        <button className="rail-item" title="Help" aria-label="Open help" onClick={() => setShowHelp((v) => !v)}>
          <CircleHelp size={19} />
        </button>
        {isSupabaseConfigured && authSession && (
          <button
            className="rail-item"
            title={`Sign out (${authSession.user.email || 'Account'})`}
            aria-label="Sign out"
            onClick={handleSignOut}
          >
            <LogOut size={18} />
          </button>
        )}
        <div className="avatar-small" aria-hidden="true">
          {profile?.candidate_name?.[0] || authSession?.user?.email?.[0]?.toUpperCase() || 'Y'}
        </div>
      </aside>

      {showHelp && (
        <div className="help-popover" role="dialog" aria-modal="false" aria-labelledby="help-title">
          <div className="settings-head">
            <strong id="help-title">Practice help</strong>
            <button className="icon-button" onClick={() => setShowHelp(false)} aria-label="Close help">
              <X size={15} />
            </button>
          </div>
          <p>
            Upload or paste a resume, add the target role and optional job description, then build an interview plan.
          </p>
          <p>Voice practice needs the gateway and microphone. Text practice always works.</p>
        </div>
      )}

      <main className="main-area">
        <div className="sr-only" aria-live="polite" aria-atomic="true">
          {assistantLive || partial || voiceMessage || ''}
        </div>
        <header className="topbar">
          <div className="breadcrumb">
            <span>Interview Studio</span>
            {view !== 'setup' && (
              <>
                <span className="crumb-sep">/</span>
                <span>{view === 'interview' ? 'Live interview' : 'Assessment'}</span>
              </>
            )}
          </div>
          <div className="topbar-right">
            {view === 'interview' && wsState === 'reconnecting' && (
              <span className="ws-pill reconnecting" role="status">
                <WifiOff size={12} /> Reconnecting…
              </span>
            )}
            <span className={cx('status-dot', liveVoices ? 'online' : 'offline')} />
            <span className="gateway-label">
              {liveVoices
                ? 'Voice gateway ready'
                : voiceStatus?.gateway_reachable
                  ? 'Gateway found · agent offline'
                  : 'Text mode available'}
            </span>
            <button
              className="icon-button"
              aria-label="Voice gateway settings"
              aria-expanded={showSettings}
              onClick={openVoiceSettings}
            >
              <Settings2 size={17} />
            </button>
          </div>
          {showSettings && (
            <div className="settings-popover" role="dialog" aria-modal="false" aria-labelledby="voice-settings-title">
              <div className="settings-head">
                <strong id="voice-settings-title">Voice gateway</strong>
                <div className="settings-head-actions">
                  <button
                    className="icon-button"
                    onClick={refreshVoiceStatus}
                    aria-label="Refresh voice gateway status"
                    title="Refresh status"
                  >
                    <RefreshCw size={14} />
                  </button>
                  <button className="icon-button" onClick={() => setShowSettings(false)} aria-label="Close settings">
                    <X size={15} />
                  </button>
                </div>
              </div>
              <p>Connect this workspace to your Voice Gateway service.</p>
              <label>
                HTTP address
                <input
                  value={voiceConfig.http_url}
                  onChange={(e) => setVoiceConfig({ ...voiceConfig, http_url: e.target.value })}
                />
              </label>
              <label>
                WebSocket address
                <input
                  value={voiceConfig.ws_url}
                  onChange={(e) => setVoiceConfig({ ...voiceConfig, ws_url: e.target.value })}
                />
              </label>
              <label>
                Agent ID
                <input
                  value={voiceConfig.agent_id}
                  onChange={(e) => setVoiceConfig({ ...voiceConfig, agent_id: e.target.value })}
                />
              </label>
              <label>
                Agent API key
                <input
                  type="password"
                  value={voiceConfig.api_key}
                  onChange={(e) => setVoiceConfig({ ...voiceConfig, api_key: e.target.value })}
                  placeholder="Leave blank to keep current key"
                  autoComplete="new-password"
                />
              </label>
              <div className="settings-actions">
                <span>{configSaved ? 'Saved · reconnecting' : ''}</span>
                <button className="button button-primary" onClick={saveVoiceSettings} disabled={busy}>
                  {busy ? <LoaderCircle className="spin" size={14} /> : null}
                  Save settings
                </button>
              </div>
            </div>
          )}
        </header>

        {error && (
          <div className="notice error-notice" role="alert">
            <span>{error}</span>
            <button onClick={() => setError('')} aria-label="Dismiss">
              <X size={16} />
            </button>
          </div>
        )}

        {view === 'setup' && (
          <div className="setup-layout">
            <section className="setup-main">
              <div className="page-heading">
                <div>
                  <h1>Let’s get you ready.</h1>
                  <p>A little context makes the conversation feel a lot more like the real thing.</p>
                </div>
                <div className="heading-actions">
                  <div className="session-chip">
                    <span className="chip-dot" />
                    Private practice
                  </div>
                  <button className="button button-primary heading-action" onClick={analyze} disabled={busy}>
                    {busy ? (
                      <>
                        <LoaderCircle className="spin" size={16} />
                        Reading your experience…
                      </>
                    ) : (
                      <>
                        <Sparkles size={16} />
                        Build interview plan
                        <ArrowRight size={16} />
                      </>
                    )}
                  </button>
                </div>
              </div>

              {interview && (
                <div className="active-session-banner">
                  <div>
                    <strong>
                      {interview.status === 'completed'
                        ? 'Previous interview completed'
                        : 'Interview session in progress'}
                    </strong>
                    <span>
                      {interview.profile.target_role} · {candidateTurnCount} response
                      {candidateTurnCount === 1 ? '' : 's'}
                    </span>
                  </div>
                  <div className="active-session-actions">
                    <button
                      className="button button-quiet"
                      onClick={() => setView(interview.status === 'completed' ? 'report' : 'interview')}
                    >
                      {interview.status === 'completed' ? 'View report' : 'Resume'}
                    </button>
                    <button className="button button-quiet" onClick={resetInterview}>
                      <RotateCcw size={14} />
                      New session
                    </button>
                  </div>
                </div>
              )}

              <div className="form-block">
                <div className="section-title">
                  <span className="section-index">A</span>
                  <div>
                    <h2>Your next role</h2>
                    <p>What are you preparing to interview for?</p>
                  </div>
                </div>
                <label className="field-label" htmlFor="role">
                  Target role
                </label>
                <input
                  id="role"
                  className="text-field"
                  value={role}
                  onChange={(e) => setRole(e.target.value)}
                  placeholder="e.g. Backend Software Engineer"
                />
                <label className="field-label field-label-gap" htmlFor="role-level">
                  Role level
                </label>
                <select
                  id="role-level"
                  className="text-field"
                  value={roleLevel}
                  onChange={(e) => setRoleLevel(e.target.value as any)}
                >
                  <option value="intern">Intern / Student</option>
                  <option value="junior">Junior (0–2 yrs)</option>
                  <option value="mid">Mid-level (2–5 yrs)</option>
                  <option value="senior">Senior (5+ yrs)</option>
                  <option value="staff">Staff / Principal</option>
                </select>
                <label className="field-label field-label-gap" htmlFor="jd">
                  Job description <span className="optional">Optional, but helpful</span>
                </label>
                <textarea
                  id="jd"
                  className="text-field textarea-jd"
                  value={jd}
                  onChange={(e) => setJd(e.target.value)}
                  placeholder="Paste the responsibilities and qualifications you want to practice against…"
                />
              </div>

              <div className="form-block resume-block">
                <div className="section-title">
                  <span className="section-index">B</span>
                  <div>
                    <h2>Your experience</h2>
                    <p>We’ll use it to ask questions that actually fit your background.</p>
                  </div>
                </div>
                <input
                  ref={fileRef}
                  type="file"
                  accept=".pdf,.docx,.txt,.md"
                  hidden
                  onChange={(e) => pickFile(e.target.files?.[0])}
                />
                {file ? (
                  <div className="file-selected">
                    <div className="file-icon">
                      <FileText size={19} />
                    </div>
                    <div className="file-details">
                      <strong>{file.name}</strong>
                      <span>{(file.size / 1024).toFixed(0)} KB · Ready to analyze</span>
                    </div>
                    <button
                      className="icon-button"
                      aria-label="Remove file"
                      onClick={() => {
                        setFile(null)
                        if (fileRef.current) fileRef.current.value = ''
                      }}
                    >
                      <X size={16} />
                    </button>
                  </div>
                ) : (
                  <div
                    className="upload-zone"
                    onDragOver={(e) => e.preventDefault()}
                    onDrop={(e) => {
                      e.preventDefault()
                      pickFile(e.dataTransfer.files[0])
                    }}
                  >
                    <button className="upload-pick" onClick={() => fileRef.current?.click()}>
                      <span className="upload-icon">
                        <Upload size={19} />
                      </span>
                      <span>
                        <strong>Drop your resume here</strong>
                        <small>
                          or <u>browse files</u>
                        </small>
                      </span>
                    </button>
                    <span className="file-types">PDF, DOCX, TXT or MD · up to 10 MB</span>
                  </div>
                )}
                <div className="divider-label">
                  <span>or paste your resume</span>
                </div>
                <label className="field-label" htmlFor="resume-text">
                  Resume text
                </label>
                <textarea
                  id="resume-text"
                  className="text-field resume-textarea"
                  value={resumeText}
                  onChange={(e) => {
                    setResumeText(e.target.value)
                    if (e.target.value) setFile(null)
                  }}
                  placeholder="Paste the text of your resume here…"
                  aria-describedby="resume-hint"
                />
                <span id="resume-hint" className="field-hint">
                  {resumeText.trim().length > 0 && resumeText.trim().length < 20
                    ? 'Add at least 20 characters to build a plan.'
                    : 'Paste at least 20 characters for a stronger match.'}
                </span>
                <div className="form-footer">
                  <span className="privacy-note">
                    <Check size={14} /> Your resume stays in this workspace
                  </span>
                </div>
              </div>

              {profile && (
                <div className="profile-preview">
                  <div className="profile-head">
                    <div className="profile-person">
                      <div className="avatar-large">{profile.candidate_name?.[0] || 'C'}</div>
                      <div>
                        <h2>{profile.candidate_name}</h2>
                        <p>{profile.headline || profile.target_role}</p>
                      </div>
                    </div>
                    <span className="match-badge">{profile.jd_alignment.match_score}% role match</span>
                  </div>
                  <p className="profile-summary">{profile.summary}</p>
                  <div className="skill-line">
                    {profile.technical_skills.all_skills.slice(0, 8).map((s) => (
                      <span className="skill-pill" key={s}>
                        {s}
                      </span>
                    ))}
                  </div>
                  <button className="button button-primary start-button" onClick={startInterview} disabled={busy}>
                    {busy ? <LoaderCircle className="spin" size={16} /> : <Play size={16} fill="currentColor" />}
                    Start your interview
                    <ArrowRight size={16} />
                  </button>
                </div>
              )}
            </section>

            <aside className="setup-aside">
              <div className="aside-card session-preview">
                <h3>A conversation, not a quiz.</h3>
                <p>
                  {profile
                    ? 'Your plan will follow your resume and target role.'
                    : 'Add a resume and target role to shape your practice.'}
                </p>
                <div className="round-list">
                  <div className="round-row">
                    <span className="round-marker tech">{profile?.candidate_name?.[0] || 'A'}</span>
                    <div>
                      <strong>{profile?.target_role || role}</strong>
                      <small>
                        {profile?.role_level || roleLevel} level
                        {profile?.jd_alignment?.focus_areas?.length
                          ? ` · ${profile.jd_alignment.focus_areas.slice(0, 2).join(', ')}`
                          : ''}
                      </small>
                    </div>
                  </div>
                </div>
                <div className="session-duration">
                  <Clock3 size={15} />
                  <span>{profile ? 'Rounds adapt as you answer' : 'Plan length will appear after analysis'}</span>
                </div>
              </div>
              <div className="aside-card voice-card">
                <div className="voice-card-icon">
                  <Headphones size={18} />
                </div>
                <div>
                  <strong>Speak naturally</strong>
                  <p>Voice practice is available when the gateway is connected. Text practice is always ready.</p>
                </div>
                {voiceStatus?.registered ? (
                  <span className="voice-ready">Ready</span>
                ) : (
                  <span className="voice-wait">Text fallback</span>
                )}
              </div>
              <p className="footnote">Your practice is for your growth. This is not a hiring decision.</p>
            </aside>
          </div>
        )}

        {view === 'interview' && interview && (
          <div className="interview-layout">
            <section className="interview-conversation">
              <div className="interview-title-row">
                <div>
                  <button className="back-link" onClick={() => setView('setup')}>
                    <ArrowLeft size={15} /> Session setup
                  </button>
                  <h1>{activeRound?.title?.replace(/^Round \d: /, '') || 'Interview'}</h1>
                  <p>
                    {activeRound?.interviewer_name || 'Your interviewer'} <span className="dot-sep">·</span>{' '}
                    {interview.profile.target_role}
                  </p>
                </div>
                <div className="interview-header-actions">
                  <button className="button button-quiet" onClick={() => setMode(mode === 'voice' ? 'text' : 'voice')}>
                    {mode === 'voice' ? (
                      <>
                        <FileText size={15} />
                        Use text
                      </>
                    ) : (
                      <>
                        <Headphones size={15} />
                        Use voice
                      </>
                    )}
                  </button>
                  <button
                    className="button button-quiet mobile-only-action"
                    onClick={openReport}
                    disabled={busy}
                  >
                    <Sparkles size={15} />
                    Finish
                  </button>
                </div>
              </div>

              <div className="conversation-scroll" ref={scrollRef}>
                <div className="round-separator">
                  <span>
                    ROUND {interview.current_round_index + 1} OF {interview.rounds.length}
                  </span>
                  <div />
                </div>
                {allTurns.map((turn, i) => (
                  <div
                    className={cx('message-row', turn.speaker === 'candidate' ? 'candidate-row' : 'interviewer-row')}
                    key={turn.turn_id || i}
                  >
                    {turn.speaker === 'interviewer' && (
                      <div className={cx('speaker-avatar', turn.round_type)}>{turn.interviewer_name?.[0] || 'I'}</div>
                    )}
                    <div className="message-content">
                      <div className="message-meta">
                        <strong>{turn.speaker === 'candidate' ? 'You' : turn.interviewer_name || 'Interviewer'}</strong>
                        {turn.adaptation_type && turn.adaptation_type !== 'opening' && (
                          <span className="adaptation-tag">
                            <Sparkles size={11} />
                            {turn.adaptation_type.replaceAll('_', ' ')}
                          </span>
                        )}
                      </div>
                      <p className="message-text">{turn.text}</p>
                    </div>
                    {turn.speaker === 'candidate' && (
                      <div className="candidate-avatar">{interview.profile.candidate_name?.[0] || 'Y'}</div>
                    )}
                  </div>
                ))}

                {pendingAnswer && (
                  <div className="message-row candidate-row pending-row">
                    <div className="message-content">
                      <div className="message-meta">
                        <strong>You</strong>
                        <span className="adaptation-tag">Sending…</span>
                      </div>
                      <p className="message-text">{pendingAnswer}</p>
                    </div>
                    <div className="candidate-avatar">{interview.profile.candidate_name?.[0] || 'Y'}</div>
                  </div>
                )}

                {sending && !assistantLive && (
                  <div className="message-row interviewer-row" role="status" aria-live="polite">
                    <div className="speaker-avatar">{activeRound?.interviewer_name?.[0] || 'I'}</div>
                    <div className="message-content thinking-content">
                      <div className="message-meta">
                        <strong>{activeRound?.interviewer_name || 'Interviewer'}</strong>
                        <span className="live-tag">
                          <Orb state="reasoning" size={15} />
                          Thinking…
                        </span>
                      </div>
                      <p className="message-text thinking-text">Reviewing your response and preparing the next question…</p>
                    </div>
                  </div>
                )}

                {assistantLive && (
                  <div className="message-row interviewer-row">
                    <div className="speaker-avatar">{activeRound?.interviewer_name?.[0] || 'I'}</div>
                    <div className="message-content">
                      <div className="message-meta">
                        <strong>{activeRound?.interviewer_name}</strong>
                        <span className="live-tag">
                          <Orb state="reasoning" size={15} />
                          Speaking
                        </span>
                      </div>
                      <p className="message-text">{assistantLive}</p>
                    </div>
                  </div>
                )}

                {partial && (
                  <div className="live-caption">
                    <span className="caption-dot" />
                    Listening <span>{partial}</span>
                  </div>
                )}
                <div className="conversation-bottom" />
              </div>

              <div className="response-area">
                {interview.status === 'completed' ? (
                  <div className="completed-bar">
                    <span>This interview is complete.</span>
                    <div className="completed-bar-actions">
                      <button className="button button-primary" onClick={openReport} disabled={busy}>
                        View assessment <ArrowRight size={15} />
                      </button>
                      <button className="button button-quiet" onClick={resetInterview}>
                        <RotateCcw size={15} /> New interview
                      </button>
                    </div>
                  </div>
                ) : mode === 'voice' ? (
                  <div className="voice-control-wrap">
                    <div className="voice-state-copy">
                      <span className={cx('voice-indicator', voice)} />
                      <span>{voiceMessage || 'When you’re ready, join by voice.'}</span>
                    </div>
                    {voice === 'live' ? (
                      <button className="voice-main-button voice-stop" onClick={stopVoice}>
                        <Square size={17} fill="currentColor" />
                        End voice session
                      </button>
                    ) : (
                      <button
                        className="voice-main-button"
                        onClick={startVoice}
                        disabled={voice === 'connecting' || !voiceStatus?.registered}
                      >
                        {voice === 'connecting' ? <LoaderCircle className="spin" size={19} /> : <Mic size={19} />}
                        <span>
                          {voice === 'connecting'
                            ? 'Connecting…'
                            : voice === 'error'
                              ? 'Try voice again'
                              : 'Join by voice'}
                        </span>
                        <AudioLines size={19} />
                      </button>
                    )}
                    {!voiceStatus?.registered && (
                      <span className="voice-hint">
                        Voice gateway unavailable. <button onClick={() => setMode('text')}>Continue in text</button>
                      </span>
                    )}
                  </div>
                ) : (
                  <div className="text-compose">
                    <textarea
                      value={answer}
                      onChange={(e) => setAnswer(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter' && !e.shiftKey) {
                          e.preventDefault()
                          sendAnswer()
                        }
                      }}
                      disabled={sending}
                      placeholder="Take a moment, then write your response…"
                      aria-label="Your interview response"
                    />
                    <div className="compose-footer">
                      <span>
                        {sending
                          ? 'Sending response…'
                          : 'Press Enter to send · Shift + Enter for a new line'}
                      </span>
                      <button
                        className="send-button"
                        onClick={sendAnswer}
                        disabled={sending || busy || !answer.trim()}
                        aria-label="Send response"
                      >
                        {sending ? <LoaderCircle className="spin" size={16} /> : <Send size={16} />}
                      </button>
                    </div>
                  </div>
                )}
              </div>
            </section>

            <aside className="interview-sidebar">
              <div className="sidebar-progress">
                <div className="sidebar-heading">
                  <span>YOUR PROGRESS</span>
                  <span>{candidateTurnCount} responses</span>
                </div>
                {interview.rounds.map((r, i) => (
                  <div
                    className={cx(
                      'progress-round',
                      i === interview.current_round_index && 'current',
                      r.completed && 'done'
                    )}
                    key={r.round_type}
                  >
                    <span className="progress-node">{r.completed ? <Check size={12} /> : i + 1}</span>
                    <div>
                      <strong>{r.title.replace(/^Round \d: /, '')}</strong>
                      <small>{r.interviewer_name}</small>
                    </div>
                  </div>
                ))}
              </div>
              <div className="sidebar-note">
                <span className="note-icon">
                  <Sparkles size={15} />
                </span>
                <p>Follow-ups adapt to what you share. There’s no single “right” answer.</p>
              </div>
              <div className="sidebar-spacer" />
              <div className="session-control">
                <span className="session-clock">
                  <Clock3 size={14} />
                  {interview.status === 'completed' ? 'Completed' : 'In progress'}
                </span>
                <button className="end-link" onClick={openReport} disabled={busy}>
                  Finish & view assessment
                  <ArrowRight size={14} />
                </button>
                <button className="end-link secondary-link" onClick={resetInterview} disabled={busy}>
                  Start new interview
                  <RotateCcw size={14} />
                </button>
              </div>
            </aside>
          </div>
        )}

        {view === 'report' && interview && (
          <ReportView
            interview={interview}
            onBack={() => setView('interview')}
            onNewInterview={resetInterview}
            busy={busy}
          />
        )}
      </main>
    </div>
  )
}

function ReportView({
  interview,
  onBack,
  onNewInterview,
  busy,
}: {
  interview: Interview
  onBack: () => void
  onNewInterview: () => void
  busy: boolean
}) {
  const r = interview.report
  const dims = [
    r?.technical_knowledge,
    r?.communication_skills,
    r?.problem_solving,
    r?.confidence_and_delivery,
  ].filter(Boolean)
  const recommendationLabel = r?.hiring_recommendation
    ? String(r.hiring_recommendation).startsWith('Practice signal')
      ? r.hiring_recommendation
      : `Practice signal · ${r.hiring_recommendation}`
    : ''

  return (
    <div className="report-page">
      <button className="back-link" onClick={onBack}>
        <ArrowLeft size={15} /> Back to interview
      </button>
      <div className="report-heading">
        <div>
          <h1>Your practice, reflected.</h1>
          <p>A useful read on what you know and how you bring it across.</p>
        </div>
        <div className="report-heading-actions">
          <button className="button button-quiet" onClick={() => window.print()}>
            Save as PDF <ArrowDown size={15} />
          </button>
          <button className="button button-primary" onClick={onNewInterview}>
            <RotateCcw size={15} /> New interview
          </button>
        </div>
      </div>

      {r ? (
        <>
          <section className="report-summary">
            <div className="score-block">
              <span className="score-number">{r.overall_score}</span>
              <span className="score-denom">/100</span>
              <span className="recommendation">{recommendationLabel}</span>
            </div>
            <div className="summary-copy">
              <h2>{r.executive_summary}</h2>
              <p className="report-role">{interview.profile.target_role}</p>
              <p>{r.communication_vs_knowledge_insight}</p>
            </div>
          </section>

          <section className="report-section">
            <div className="report-section-head">
              <div>
                <h2>What came through</h2>
                <p>Four dimensions, grounded in your interview responses.</p>
              </div>
            </div>
            <div className="dimension-list">
              {dims.map((d: any) => (
                <article className="dimension-row" key={d.dimension}>
                  <div className="dimension-score">
                    <strong>{d.score}</strong>
                    <span>/ 100</span>
                  </div>
                  <div className="dimension-main">
                    <div className="dimension-title">
                      <h3>{d.dimension}</h3>
                      <span className="dimension-verdict">{d.verdict}</span>
                    </div>
                    <p>{d.summary}</p>
                    <div className="dimension-columns">
                      <div>
                        <strong>Strengths</strong>
                        {(d.strengths || []).slice(0, 2).map((x: string) => (
                          <span key={x}>
                            <Check size={13} />
                            {x}
                          </span>
                        ))}
                      </div>
                      <div>
                        <strong>To build on</strong>
                        {(d.gaps || []).slice(0, 2).map((x: string) => (
                          <span key={x}>
                            <ArrowRight size={13} />
                            {x}
                          </span>
                        ))}
                      </div>
                    </div>
                  </div>
                </article>
              ))}
            </div>
          </section>

          <section className="report-section">
            <div className="report-section-head">
              <div>
                <h2>Try this next</h2>
                <p>Specific practice ideas from the patterns in this session.</p>
              </div>
            </div>
            <div className="improvement-list">
              {(r.areas_of_improvement || []).map((item: any, i: number) => (
                <article className="improvement-item" key={item.area}>
                  <div className="improvement-num">0{i + 1}</div>
                  <div>
                    <span className={cx('priority', item.priority?.toLowerCase())}>{item.priority} priority</span>
                    <h3>{item.area}</h3>
                    <p>{item.observed_weakness}</p>
                    <p>
                      <strong>Try:</strong> {item.actionable_recommendation}
                    </p>
                    <div className="practice-note">
                      <Sparkles size={14} />
                      <span>{item.practice_exercise}</span>
                    </div>
                    {item.example_upgrade && (
                      <details>
                        <summary>Example stronger phrasing</summary>
                        <p>{item.example_upgrade}</p>
                      </details>
                    )}
                  </div>
                </article>
              ))}
            </div>
          </section>

          <section className="report-section">
            <div className="report-section-head">
              <div>
                <h2>How each round felt</h2>
                <p>Progress through the conversation.</p>
              </div>
            </div>
            <div className="round-report-list">
              {(r.round_summaries || []).map((item: any) => (
                <div className="round-report-row" key={item.round_type}>
                  <div>
                    <span className={cx('round-marker', item.round_type)}>{item.interviewer_name?.[0]}</span>
                    <div>
                      <strong>{item.title}</strong>
                      <small>{item.interviewer_name}</small>
                    </div>
                  </div>
                  <span className="round-score">
                    {item.score}
                    <small>/100</small>
                  </span>
                  <p>{item.key_takeaway}</p>
                </div>
              ))}
            </div>
          </section>

          <section className="report-section">
            <div className="report-section-head">
              <div>
                <h2>Answer by answer</h2>
                <p>What worked and what you can sharpen in each exchange.</p>
              </div>
            </div>
            <div className="qa-list">
              {(r.question_reviews || []).map((item: any, i: number) => (
                <details className="qa-item" key={`${i}-${item.question}`}>
                  <summary>
                    <span className="qa-index">{String(i + 1).padStart(2, '0')}</span>
                    <span>{item.question}</span>
                    <span className="qa-score">{item.score}</span>
                    <ChevronDown size={16} />
                  </summary>
                  <div className="qa-detail">
                    <p className="answer-excerpt">“{item.candidate_answer_excerpt}”</p>
                    <div>
                      <strong>What worked</strong>
                      <p>{item.what_worked}</p>
                    </div>
                    <div>
                      <strong>How to elevate it</strong>
                      <p>{item.how_to_improve}</p>
                    </div>
                  </div>
                </details>
              ))}
            </div>
          </section>

          <div className="report-end">
            <span>Keep the useful parts. Leave the rest here.</span>
            <div className="report-end-actions">
              {interview.status !== 'completed' && (
                <button className="button button-quiet" onClick={onBack}>
                  Back to interview
                </button>
              )}
              <button className="button button-primary" onClick={onNewInterview}>
                Start new interview <ArrowRight size={15} />
              </button>
            </div>
          </div>
        </>
      ) : (
        <div className="report-empty">
          <div className="empty-mark">
            <Sparkles size={22} />
          </div>
          <h2>There’s something to learn from every answer.</h2>
          <p>Generate an assessment from the conversation so far. You can return to the interview any time.</p>
          <button className="button button-primary" onClick={onBack} disabled={busy}>
            {busy ? <LoaderCircle className="spin" size={16} /> : <Play size={15} />}
            Back to interview
          </button>
        </div>
      )}
    </div>
  )
}
