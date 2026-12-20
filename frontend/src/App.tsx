import { useEffect, useState } from 'react'
import { motion, AnimatePresence } from 'motion/react'
import { Activity, ActivitySquare, AlertCircle, CheckCircle2, Eye, EyeOff, FileText, LockKeyhole, ShieldCheck, Upload, ChevronRight } from 'lucide-react'

type Providers = { google: boolean; password_reset: boolean }
type DemoStatus = { demo_ready: boolean; version?: string; examples?: number; image_model_ready?: boolean; metrics?: { samples: number; test_samples: number; accuracy: number; macro_f1: number }; patient_predictions_enabled: boolean; reason?: string }
type DemoResult = { case_id: number; expected_class: number; predicted_class: number; scores: Record<string, number>; version: string; synthetic: boolean }

async function api<T>(url: string, options?: RequestInit): Promise<T> {
  const response = await fetch(url, { credentials: 'same-origin', ...options, headers: { 'Content-Type': 'application/json', ...(options?.headers || {}) } })
  const data = await response.json().catch(() => ({}))
  if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : response.status === 422 ? 'Check the information you entered.' : 'The service is temporarily unavailable.')
  return data as T
}

const AUTH_ERRORS: Record<string, string> = {
  google_state: 'Google sign-in was cancelled or expired. Please try again.',
  google_unavailable: 'Google sign-in is unavailable on this deployment.',
  google_unverified: 'Google could not verify your email.',
  google_failed: 'Google sign-in did not complete. Please try again.',
  account_exists: 'This email already has an account. Sign in with your existing method.',
}
const inputClass = 'w-full bg-[#18181B] border border-[#27272A] rounded-md py-2.5 px-3 text-sm text-white focus:border-[#A1A1AA] focus:ring-1 focus:ring-[#A1A1AA] transition-all outline-none placeholder:text-[#71717A]'
const mainButton = 'w-full bg-white text-black py-2.5 px-3 rounded-md text-sm font-semibold hover:bg-zinc-200 transition-colors flex items-center justify-center gap-2 disabled:opacity-50 disabled:cursor-not-allowed'
function Logo() {
  return <div className="flex items-center gap-2"><Activity className="w-5 h-5" aria-hidden="true" /><span className="text-sm font-semibold">CutaneX</span></div>
}
function GoogleIcon() {
  return <svg aria-hidden="true" viewBox="0 0 24 24" className="w-4 h-4"><path d="M22.56 12.25c0-.78-.07-1.53-.2-2.25H12v4.26h5.92c-.26 1.37-1.04 2.53-2.21 3.31v2.77h3.66c2.14-1.97 3.38-4.87 3.38-8.33z" fill="#4285F4"/><path d="M12 23c2.97 0 5.46-.98 7.28-2.66l-3.56-2.74c-.99.66-2.26 1.06-3.72 1.06-2.87 0-5.31-1.94-6.18-4.55H2.16v2.84C3.96 20.55 7.7 23 12 23z" fill="#34A853"/><path d="M5.82 14.11a6.6 6.6 0 0 1 0-4.22V7.05H2.16a11.03 11.03 0 0 0 0 9.9z" fill="#FBBC05"/><path d="M12 5.34c1.62 0 3.06.56 4.21 1.64l3.15-3.15C17.46 1.98 14.97 1 12 1 7.7 1 3.96 3.45 2.16 7.05l3.66 2.84C6.69 7.28 9.13 5.34 12 5.34z" fill="#EA4335"/></svg>
}

function LoginScreen({ onLogin, initialError, resetToken }: { onLogin: () => void; initialError: string; resetToken: string }) {
  const [mode, setMode] = useState<'login' | 'signup' | 'forgot' | 'reset'>(resetToken ? 'reset' : 'login')
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [visible, setVisible] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(initialError)
  const [message, setMessage] = useState('')
  const [providers, setProviders] = useState<Providers | null>(null)
  useEffect(() => { api<Providers>('/api/auth/providers').then(setProviders).catch(() => setProviders({google:false,password_reset:false})) }, [])
  const changeMode = (next: typeof mode) => { setMode(next); setPassword(''); setVisible(false); setError(''); setMessage('') }
  const submit = async (e: React.FormEvent) => {
    e.preventDefault()
    setBusy(true); setError(''); setMessage('')
    try {
      if (mode === 'forgot') {
        const data = await api<{message: string}>('/api/auth/forgot-password', { method:'POST', body:JSON.stringify({ email }) })
        setMessage(data.message)
      } else if (mode === 'reset') {
        await api('/api/auth/reset-password', {method:'POST', body:JSON.stringify({token:resetToken,new_password:password})})
        changeMode('login'); setMessage('Password updated. Sign in again.')
      } else {
        await api('/api/auth/' + mode, { method:'POST', body:JSON.stringify({email,password}) })
        onLogin()
      }
    } catch(e) { setError(e instanceof Error ? e.message : 'Please try again.') }
    finally { setBusy(false) }
  }
  const title = mode === 'login' ? 'Welcome back' : mode === 'signup' ? 'Create an account' : mode === 'reset' ? 'Set a new password' : 'Reset password'
  return (
    <main className="min-h-screen w-full flex flex-col items-center justify-center bg-black p-5 text-white">
      <motion.div initial={{opacity:0,y:8}} animate={{opacity:1,y:0}} className="w-full max-w-[400px]">
        <div className="flex justify-center mb-6"><Logo /></div>
        <h1 className="text-[28px] font-semibold tracking-tight text-center mb-2">{title}</h1>
        <p className="text-[#A1A1AA] text-sm text-center mb-6">{mode === 'login' ? 'Sign in to your dermatology research workspace.' : mode === 'signup' ? 'Create an account to explore the research demo.' : mode === 'reset' ? 'Choose a strong, unique password.' : 'Enter the email associated with your account.'}</p>
        {error && <p role="alert" className="mb-4 rounded-md border border-red-500/30 bg-red-500/10 p-3 text-sm text-red-300">{error}</p>}
        {message && <p role="status" className="mb-4 rounded-md border border-green-500/30 bg-green-500/10 p-3 text-sm text-green-300">{message}</p>}
        <form onSubmit={submit} className="space-y-4" aria-busy={busy}>
          {mode !== 'reset' && <div className="space-y-2">
            <label htmlFor="email" className="text-sm font-medium block">Email</label>
            <input id="email" name="email" type="email" autoComplete="email" required maxLength={254} value={email} onChange={e=>setEmail(e.target.value)} placeholder="m@example.com" className={inputClass}/>
          </div>}
          {mode !== 'forgot' && <div className="space-y-2">
            <div className="flex justify-between items-center gap-2">
              <label htmlFor="password" className="text-sm font-medium">Password</label>
              {mode==='login' && <button type="button" onClick={()=>changeMode('forgot')} className="text-xs text-zinc-400 hover:text-white focus-visible:outline-2">Forgot password?</button>}
            </div>
            <div className="relative">
              <input id="password" name="password" type={visible?'text':'password'} autoComplete={mode==='login'?'current-password':'new-password'} required minLength={mode==='login'?1:12} maxLength={128} value={password} onChange={e=>setPassword(e.target.value)} placeholder="••••••••" className={inputClass+' pr-12'}/>
              <button type="button" aria-label={visible?'Hide password':'Show password'} aria-pressed={visible} onClick={()=>setVisible(!visible)} className="absolute right-0 top-0 h-full px-3 text-zinc-400 hover:text-white">{visible?<EyeOff size={18}/>:<Eye size={18}/>}</button>
            </div>
            {mode !== 'login' && <p className="text-xs text-zinc-400">Use at least 12 characters.</p>}
          </div>}
          {mode === 'forgot' && providers?.password_reset === false && <p className="text-xs text-zinc-400">Reset email is not configured on this deployment. Contact the project maintainer.</p>}
          <button className={mainButton} type="submit" disabled={busy || (mode!=='reset'&&!email) || (mode!=='forgot'&&!password) || (mode==='forgot' && providers?.password_reset!==true)}>
            {busy?<Activity className="w-4 h-4 motion-safe:animate-spin"/>:null}
            {mode==='login'?'Sign In':mode==='signup'?'Sign Up':mode==='reset'?'Update password':'Send Reset Link'}
          </button>
        </form>
        {mode==='login' && <div className="mt-6">
          <div className="flex items-center gap-3 text-[11px] text-[#A1A1AA] uppercase tracking-wider mb-4"><span className="flex-1 border-t border-zinc-800"/>or continue with<span className="flex-1 border-t border-zinc-800"/></div>
          <button disabled={providers?.google!==true} onClick={()=>{window.location.assign('/api/auth/google/login')}} className="w-full flex justify-center items-center gap-2 py-2.5 rounded-md bg-[#18181B] hover:bg-[#27272A] text-sm font-medium disabled:opacity-50 disabled:cursor-not-allowed"><GoogleIcon/>Google</button>
          {providers?.google===false && <p className="text-xs text-zinc-400 mt-2 text-center">Google sign-in is available only on a configured domain.</p>}
        </div>}
        <p className="mt-7 text-center text-sm text-zinc-400">{mode==='login'?<>Don't have an account? <button onClick={()=>changeMode('signup')} className="text-white hover:underline">Sign up</button></>:<>Back to <button onClick={()=>changeMode('login')} className="text-white hover:underline">Sign in</button></>}</p>
        <div className="mt-8 pt-5 border-t border-zinc-800 text-xs leading-relaxed text-zinc-400">
          <div className="flex items-center justify-center gap-2 mb-2"><ShieldCheck size={15}/> Educational research prototype</div>
          <p className="text-center">Explore fictional model examples. CutaneX does not diagnose skin conditions or collect patient images.</p>
          <p className="mt-2 text-center">Your account email is used for sign-in; sample research cases are not personal health records.</p>
        </div>
      </motion.div>
    </main>
  )
}

export default function App() {
  const [session, setSession] = useState<'loading'|'signed-in'|'signed-out'>('loading')
  const [tab, setTab] = useState<'imaging'|'symptoms'>('imaging')
  const [status, setStatus] = useState<DemoStatus | null>(null)
  const [caseId, setCaseId] = useState(1)
  const [result, setResult] = useState<DemoResult | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [query] = useState(() => new URLSearchParams(window.location.search))
  const authError = AUTH_ERRORS[query.get('auth_error') || ''] || ''
  const resetToken = query.get('reset') || ''
  const refreshSession = () => api('/api/auth/session').then(()=>setSession('signed-in')).catch(()=>setSession('signed-out'))
  useEffect(() => {
    localStorage.removeItem('cutanex_token')
    window.history.replaceState({}, document.title, window.location.pathname)
    refreshSession()
  }, [])
  useEffect(() => {
    if(session==='signed-in') api<DemoStatus>('/api/research/status').then(setStatus).catch(e=>setError(e.message))
  }, [session])
  const logout = async () => {
    try { await api('/api/auth/logout',{method:'POST'}); setSession('signed-out'); setStatus(null); setResult(null); setError('') }
    catch(e) {setError(e instanceof Error?e.message:'Unable to sign out.')}
  }
  const runDemo = async () => {
    setBusy(true); setResult(null); setError('')
    try { setResult(await api<DemoResult>('/api/research/demo/'+caseId, {method:'POST'})) }
    catch(e) { setError(e instanceof Error?e.message:'Demo unavailable.') }
    finally { setBusy(false) }
  }
  if(session==='loading') return <main className="min-h-screen flex items-center justify-center bg-black text-zinc-400" role="status"><Activity className="mr-2 w-5 h-5 motion-safe:animate-spin"/>Checking your session…</main>
  if(session==='signed-out') return <LoginScreen onLogin={refreshSession} initialError={authError} resetToken={resetToken}/>
  return (
    <main className="min-h-screen bg-background text-foreground flex flex-col items-center py-12 md:py-20 px-5 font-sans">
      <div className="w-full max-w-5xl">
        <header className="flex flex-col md:flex-row md:items-end justify-between gap-6 mb-8">
          <div>
            <div className="flex items-center gap-3 mb-2"><div className="w-8 h-8 rounded bg-foreground flex items-center justify-center text-background"><Activity className="w-5 h-5"/></div><h1 className="text-3xl font-medium tracking-tight">CutaneX</h1></div>
            <p className="text-muted-foreground text-sm tracking-wide uppercase">Dermatology research workspace</p>
          </div>
          <div className="flex flex-wrap items-center gap-3">
            <div className="flex bg-card border border-border p-1 rounded-xl" role="group" aria-label="Research tools">
              {(['imaging','symptoms'] as const).map(t=><button key={t} aria-pressed={tab===t} onClick={()=>{setTab(t);setError('')}} className={'flex items-center gap-2 px-4 py-2 text-sm font-medium rounded-lg '+(tab===t?'bg-foreground text-background':'text-muted-foreground hover:text-foreground')}>{t==='imaging'?<FileText size={16}/>:<ActivitySquare size={16}/>}
              {t==='imaging'?'Visual Scan':'Symptom Matrix'}</button>)}
            </div>
            <button onClick={logout} className="text-sm text-muted-foreground hover:text-white px-4 py-2 border border-border rounded-xl bg-card">Logout</button>
          </div>
        </header>
        <aside className="flex items-start gap-3 bg-card border border-border rounded-xl p-4 mb-6 text-sm text-muted-foreground">
          <ShieldCheck className="shrink-0 mt-0.5 text-foreground" size={19}/>
          <div><p className="font-medium text-foreground mb-1">Research mode — not a diagnosis</p><p>Only fictional examples are supported. Patient data and clinical predictions are disabled pending independent validation.</p></div>
        </aside>
        {error&&<p role="alert" className="mb-6 rounded-lg text-red-300 border border-red-500/30 bg-red-500/10 p-4 text-sm">{error}</p>}
        <AnimatePresence mode="wait">
          {tab==='imaging'?<motion.div key="imaging" initial={{opacity:0,y:5}} animate={{opacity:1,y:0}} exit={{opacity:0}} className="grid grid-cols-1 md:grid-cols-2 gap-6">
            <section className="bg-card border border-border rounded-2xl p-8 min-h-[330px] flex flex-col items-center justify-center text-center">
              <div className="w-16 h-16 rounded-2xl bg-muted border border-border flex items-center justify-center mb-5"><Upload className="text-muted-foreground" size={27}/></div>
              <h2 className="font-medium mb-2">Visual Scan</h2><p className="text-sm text-muted-foreground max-w-[280px]">Image inference is paused. Training weights and independent validation are required before this feature can accept images.</p>
              <div className="mt-5 flex items-center gap-2 text-xs text-zinc-400"><LockKeyhole size={14}/> Patient image uploads disabled</div>
            </section>
            <section className="bg-card border border-border rounded-2xl p-8">
              <h2 className="text-sm font-medium border-b border-border pb-4 mb-6">Model readiness</h2>
              <div className="flex gap-3 text-muted-foreground"><AlertCircle size={20} className="shrink-0"/><div><p className="text-foreground font-medium">Image model not ready</p><p className="text-sm mt-2">The image training pipeline is separate from the web app. Model weights must be supplied and evaluated before any clinical deployment.</p></div></div>
              <button onClick={()=>setTab('symptoms')} className="mt-8 text-sm flex items-center gap-1 hover:underline">Explore the synthetic demonstration <ChevronRight size={15}/></button>
            </section>
          </motion.div>:<motion.section key="symptoms" initial={{opacity:0,y:5}} animate={{opacity:1,y:0}} exit={{opacity:0}} className="bg-card border border-border rounded-2xl p-6 md:p-10">
            <h2 className="text-xl font-medium mb-2">Symptom Matrix — fictional cases</h2>
            <p className="text-sm text-muted-foreground mb-6">Select a fixed sample to see how the research classifier handles simulated features. Class numbers are educational labels, not diagnoses.</p>
            {status?.metrics&&<div className="grid grid-cols-2 md:grid-cols-4 gap-3 mb-7">
              <Metric title="Synthetic samples" value={status.metrics.samples.toLocaleString()}/>
              <Metric title="Held-out samples" value={status.metrics.test_samples.toLocaleString()}/>
              <Metric title="Synthetic accuracy" value={(status.metrics.accuracy*100).toFixed(2)+'%'}/>
              <Metric title="Synthetic macro F1" value={(status.metrics.macro_f1*100).toFixed(2)+'%'}/>
            </div>}
            {status?.demo_ready?<><label htmlFor="case" className="text-sm font-medium block mb-2">Fictional sample</label>
            <div className="flex flex-col sm:flex-row gap-3"><select id="case" value={caseId} onChange={e=>{setCaseId(Number(e.target.value));setResult(null)}} className={inputClass+' flex-1'}>{Array.from({length:status.examples||0},(_,i)=><option key={i+1} value={i+1}>Sample {i+1}</option>)}</select>
            <button className="bg-foreground text-background px-7 py-3 rounded-xl font-semibold text-sm flex items-center justify-center gap-2 disabled:opacity-50" disabled={busy} onClick={runDemo}>{busy?<Activity size={16} className="motion-safe:animate-spin"/>:null}Run example</button></div></>:<p role="status" className="text-sm text-muted-foreground">Research demo is {status?'unavailable':'loading'}.</p>}
            {result&&<div className="mt-7 border border-border rounded-xl p-5 md:p-6" role="status">
              <div className="flex items-center gap-2 text-sm text-muted-foreground mb-3"><CheckCircle2 size={18}/> Synthetic inference complete</div>
              <div className="flex flex-wrap items-center gap-4 justify-between mb-6"><div><p className="text-xs text-muted-foreground">Predicted research label</p><h3 className="text-3xl font-medium">Class {result.predicted_class}</h3></div><div className="text-sm text-zinc-400">Expected: Class {result.expected_class}</div></div>
              <p className="text-sm text-zinc-400 mb-3">Classifier scores (not clinical probabilities)</p>
              <div className="space-y-3">{Object.entries(result.scores).sort((a,b)=>b[1]-a[1]).map(([label,score])=><div key={label}><div className="flex justify-between text-xs mb-1"><span>Class {label}</span><span>{(score*100).toFixed(1)}%</span></div><div className="bg-muted h-1.5 rounded-full"><div className="bg-foreground h-full rounded-full" style={{width:score*100+'%'}}/></div></div>)}</div>
            </div>}
          </motion.section>}
        </AnimatePresence>
        <footer className="text-xs text-muted-foreground mt-8 text-center">CutaneX · {status?.version || 'Research prototype'} · No patient data is accepted.</footer>
      </div>
    </main>
  )
}
function Metric({title,value}:{title:string;value:string}) {
  return <div className="rounded-xl bg-background border border-border p-4"><p className="text-xs text-muted-foreground mb-2">{title}</p><p className="text-xl font-semibold tracking-tight">{value}</p></div>
}
