import { useState, useRef, useCallback, useEffect } from 'react'
import { motion, AnimatePresence } from 'motion/react'
import { Upload, Activity, CheckCircle2, FileText, ActivitySquare, AlertCircle, Github } from 'lucide-react'

const SYMPTOMS = {
  itching: 'Itching (Pruritus)',
  rash: 'Rash / Erythema',
  skin_peeling: 'Skin Peeling',
  dry_skin: 'Dry Skin',
  fever: 'Fever',
  redness: 'Redness',
  blisters: 'Blisters / Vesicles',
  pain: 'Pain / Tenderness',
  spreading: 'Rapid Spreading',
  odor: 'Unusual Odor',
  scaling: 'Scaling / Flaking',
  swelling: 'Swelling (Edema)',
}

// Framer Motion Variants
const containerVariants = {
  hidden: { opacity: 0 },
  show: { opacity: 1, transition: { staggerChildren: 0.05, delayChildren: 0.1 } }
}
const itemVariants = {
  hidden: { opacity: 0, y: 15 },
  show: { opacity: 1, y: 0, transition: { type: 'spring', stiffness: 300, damping: 24 } }
}
const pageVariants = {
  initial: { opacity: 0, y: 10, filter: 'blur(4px)' },
  animate: { opacity: 1, y: 0, filter: 'blur(0px)', transition: { duration: 0.4, ease: [0.22, 1, 0.36, 1] } },
  exit: { opacity: 0, y: -10, filter: 'blur(4px)', transition: { duration: 0.3, ease: [0.22, 1, 0.36, 1] } }
}

function LoginScreen({ onLogin }: { onLogin: (token: string) => void }) {
  const [mode, setMode] = useState<'login' | 'signup' | 'forgot'>('login')
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [message, setMessage] = useState('')

  const handleAuth = async (e: React.FormEvent) => {
    e.preventDefault()
    setLoading(true)
    setError('')
    setMessage('')

    try {
      if (mode === 'forgot') {
        const res = await fetch('http://localhost:8000/api/auth/forgot-password', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ email })
        })
        const data = await res.json()
        if (!res.ok) throw new Error(data.detail || 'Failed to send reset link')
        setMessage(data.message)
        setTimeout(() => setMode('login'), 3000)
      } else {
        const endpoint = mode === 'signup' ? '/api/auth/signup' : '/api/auth/login'
        const res = await fetch(`http://localhost:8000${endpoint}`, {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ email, password })
        })
        const data = await res.json()
        if (!res.ok) throw new Error(data.detail || 'Authentication failed')
        onLogin(data.access_token)
      }
    } catch (err: any) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  const handleOAuth = async (provider: 'google' | 'github') => {
    try {
      const res = await fetch(`http://localhost:8000/api/auth/${provider}/callback`)
      const data = await res.json()
      if (data.access_token) {
        onLogin(data.access_token)
      }
    } catch (e) {
      setError(`Failed to mock ${provider} login`)
    }
  }

  return (
    <div className="min-h-screen w-full flex items-center justify-center bg-black p-4 font-sans text-white">
      <motion.div 
        key={mode}
        initial={{ opacity: 0, y: 10 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.4 }}
        className="w-full max-w-[400px] flex flex-col items-center"
      >
        <div className="flex items-center gap-2 mb-6">
          <Activity className="w-5 h-5 text-white" />
          <span className="text-sm font-semibold">CutaneX</span>
        </div>

        <h1 className="text-[28px] font-semibold tracking-tight mb-2">
          {mode === 'login' ? 'Welcome back' : mode === 'signup' ? 'Create an account' : 'Reset password'}
        </h1>
        <p className="text-[#A1A1AA] text-sm mb-6 text-center">
          {mode === 'login' ? 'Enter your credentials to access your account' : mode === 'signup' ? 'Enter your details below to create your account' : 'We will send a reset link to your email'}
        </p>

        {error && <div className="w-full bg-red-500/10 border border-red-500/20 text-red-400 text-sm p-3 rounded-md mb-4 text-center">{error}</div>}
        {message && <div className="w-full bg-green-500/10 border border-green-500/20 text-green-400 text-sm p-3 rounded-md mb-4 text-center">{message}</div>}

        <form onSubmit={handleAuth} className="w-full space-y-4">
          <div className="space-y-2">
            <label className="text-sm font-medium text-white block">Email</label>
            <input 
              type="email" 
              required
              value={email}
              onChange={e => setEmail(e.target.value)}
              placeholder="m@example.com" 
              className="w-full bg-[#18181B] border border-transparent rounded-md py-2.5 px-3 text-sm text-white focus:border-[#27272A] focus:ring-1 focus:ring-[#27272A] transition-all outline-none placeholder:text-[#71717A]"
            />
          </div>
          {mode !== 'forgot' && (
            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <label className="text-sm font-medium text-white block">Password</label>
                {mode === 'login' && (
                  <button type="button" onClick={() => {setMode('forgot'); setError('')}} className="text-xs text-[#A1A1AA] hover:text-white transition-colors">Forgot password?</button>
                )}
              </div>
              <input 
                type="password" 
                required
                value={password}
                onChange={e => setPassword(e.target.value)}
                placeholder="••••••••" 
                className="w-full bg-[#18181B] border border-transparent rounded-md py-2.5 px-3 text-sm text-white focus:border-[#27272A] focus:ring-1 focus:ring-[#27272A] transition-all outline-none placeholder:text-[#71717A]"
              />
            </div>
          )}

          <button 
            type="submit"
            disabled={loading || !email || (mode !== 'forgot' && !password)}
            className="w-full bg-white text-black py-2.5 rounded-md text-sm font-semibold mt-2 hover:bg-gray-100 transition-all flex items-center justify-center disabled:opacity-50 disabled:cursor-not-allowed"
          >
            {loading ? <Activity className="w-4 h-4 animate-spin" /> : mode === 'login' ? 'Sign In' : mode === 'signup' ? 'Sign Up' : 'Send Reset Link'}
          </button>
        </form>

        {mode === 'login' && (
          <>
            <div className="w-full mt-6 flex items-center justify-between text-[11px] text-[#A1A1AA] uppercase tracking-wider font-medium">
              <div className="flex-1 border-t border-[#27272A]"></div>
              <span className="px-3 bg-transparent">or continue with</span>
              <div className="flex-1 border-t border-[#27272A]"></div>
            </div>

            <div className="w-full mt-6 grid grid-cols-2 gap-3">
              <button onClick={() => handleOAuth('google')} className="flex items-center justify-center gap-2 py-2.5 rounded-md bg-[#18181B] hover:bg-[#27272A] transition-colors text-sm font-medium text-white">
                <svg viewBox="0 0 24 24" className="w-4 h-4"><path d="M22.56 12.25c0-.78-.07-1.53-.2-2.25H12v4.26h5.92c-.26 1.37-1.04 2.53-2.21 3.31v2.77h3.57c2.08-1.92 3.28-4.74 3.28-8.09z" fill="#4285F4"/><path d="M12 23c2.97 0 5.46-.98 7.28-2.66l-3.57-2.77c-.98.66-2.23 1.06-3.71 1.06-2.86 0-5.29-1.93-6.16-4.53H2.18v2.84C3.99 20.53 7.7 23 12 23z" fill="#34A853"/><path d="M5.84 14.09c-.22-.66-.35-1.36-.35-2.09s.13-1.43.35-2.09V7.07H2.18C1.43 8.55 1 10.22 1 12s.43 3.45 1.18 4.93l2.85-2.22.81-.62z" fill="#FBBC05"/><path d="M12 5.38c1.62 0 3.06.56 4.21 1.64l3.15-3.15C17.45 2.09 14.97 1 12 1 7.7 1 3.99 3.47 2.18 7.07l3.66 2.84c.87-2.6 3.3-4.53 6.16-4.53z" fill="#EA4335"/></svg>
                Google
              </button>
              <button onClick={() => handleOAuth('github')} className="flex items-center justify-center gap-2 py-2.5 rounded-md bg-[#18181B] hover:bg-[#27272A] transition-colors text-sm font-medium text-white">
                <Github className="w-4 h-4" />
                GitHub
              </button>
            </div>
          </>
        )}

        <div className="mt-8 text-center text-sm text-[#A1A1AA]">
          {mode === 'login' ? (
            <>Don't have an account? <button onClick={() => {setMode('signup'); setError('')}} className="text-white hover:underline">Sign up</button></>
          ) : (
            <>Back to <button onClick={() => {setMode('login'); setError('')}} className="text-white hover:underline">Sign in</button></>
          )}
        </div>
      </motion.div>
    </div>
  )
}

export default function App() {
  const [isAuthenticated, setIsAuthenticated] = useState(false)
  const [tab, setTab] = useState<'imaging' | 'symptoms'>('imaging')
  
  useEffect(() => {
    const token = localStorage.getItem('cutanex_token')
    if (token) setIsAuthenticated(true)
  }, [])

  const handleLoginSuccess = (token: string) => {
    localStorage.setItem('cutanex_token', token)
    setIsAuthenticated(true)
  }

  const handleLogout = () => {
    localStorage.removeItem('cutanex_token')
    setIsAuthenticated(false)
  }
  
  // Imaging state
  const [image, setImage] = useState<File | null>(null)
  const [preview, setPreview] = useState<string | null>(null)
  const [imageResult, setImageResult] = useState<any>(null)
  const [loadingImg, setLoadingImg] = useState(false)
  const [isDragging, setIsDragging] = useState(false)
  
  // Symptoms state
  const [selectedSymptoms, setSelectedSymptoms] = useState<Record<string, boolean>>({})
  const [symptomResult, setSymptomResult] = useState<any>(null)
  const [loadingSym, setLoadingSym] = useState(false)
  const fileInputRef = useRef<HTMLInputElement>(null)

  const handleImageUpload = async (file: File) => {
    setImage(file)
    setPreview(URL.createObjectURL(file))
    setLoadingImg(true)
    setImageResult(null)
    const formData = new FormData()
    formData.append('file', file)

    try {
      const res = await fetch('http://localhost:8000/api/predict/image', {
        method: 'POST',
        body: formData
      })
      const data = await res.json()
      setTimeout(() => { setImageResult(data); setLoadingImg(false) }, 800)
    } catch (e) {
      console.error(e)
      setLoadingImg(false)
    }
  }

  const handleDragOver = useCallback((e: React.DragEvent) => { e.preventDefault(); setIsDragging(true) }, [])
  const handleDragLeave = useCallback((e: React.DragEvent) => { e.preventDefault(); setIsDragging(false) }, [])
  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault()
    setIsDragging(false)
    if (e.dataTransfer.files && e.dataTransfer.files[0]) handleImageUpload(e.dataTransfer.files[0])
  }, [])

  const handleSymptomToggle = (key: string) => {
    setSelectedSymptoms(prev => ({ ...prev, [key]: !prev[key] }))
  }

  const analyzeSymptoms = async () => {
    setLoadingSym(true)
    setSymptomResult(null)
    try {
      const payload: Record<string, number> = {}
      Object.keys(selectedSymptoms).forEach(k => {
        payload[k] = selectedSymptoms[k] ? 1 : 0
      })
      const res = await fetch('http://localhost:8000/api/predict/symptoms', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      })
      const data = await res.json()
      setTimeout(() => { setSymptomResult(data); setLoadingSym(false) }, 600)
    } catch (e) {
      console.error(e)
      setLoadingSym(false)
    }
  }

  if (!isAuthenticated) {
    return <LoginScreen onLogin={handleLoginSuccess} />
  }

  return (
    <div className="min-h-screen bg-background text-foreground flex flex-col items-center py-12 md:py-24 px-6 font-sans selection:bg-foreground selection:text-background overflow-x-hidden">
      <div className="w-full max-w-5xl">
        <motion.header 
          initial={{ opacity: 0, y: -20 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.6, ease: [0.22, 1, 0.36, 1] }}
          className="flex flex-col md:flex-row md:items-end justify-between gap-6 mb-16"
        >
          <div>
            <div className="flex items-center gap-3 mb-2">
              <motion.div 
                initial={{ rotate: -90, scale: 0 }} animate={{ rotate: 0, scale: 1 }} transition={{ type: 'spring', stiffness: 200, damping: 20, delay: 0.2 }}
                className="w-8 h-8 rounded bg-foreground flex items-center justify-center text-background"
              >
                <Activity className="w-5 h-5" />
              </motion.div>
              <h1 className="text-3xl font-medium tracking-tight text-foreground">CutaneX</h1>
            </div>
            <p className="text-muted-foreground text-sm tracking-wide uppercase">Dermatological Assessment Protocol</p>
          </div>
          
          <div className="flex items-center gap-4">
            <div className="flex bg-card border border-border p-1 rounded-xl shadow-sm">
              {(['imaging', 'symptoms'] as const).map((t) => (
                <button 
                  key={t} onClick={() => setTab(t)}
                  className={`relative px-5 py-2 text-sm font-medium rounded-lg transition-colors ${tab === t ? 'text-background' : 'text-muted-foreground hover:text-foreground'}`}
                >
                  {tab === t && (
                    <motion.div layoutId="tab-pill" className="absolute inset-0 bg-foreground rounded-lg shadow-sm" transition={{ type: "spring", stiffness: 400, damping: 30 }} />
                  )}
                  <span className="relative z-10 flex items-center gap-2">
                    {t === 'imaging' ? <FileText className="w-4 h-4" /> : <ActivitySquare className="w-4 h-4" />}
                    {t === 'imaging' ? 'Visual Scan' : 'Symptom Matrix'}
                  </span>
                </button>
              ))}
            </div>
            <button onClick={handleLogout} className="text-sm font-medium text-muted-foreground hover:text-foreground transition-colors px-4 py-2 border border-border rounded-xl bg-card hover:bg-muted">Logout</button>
          </div>
        </motion.header>

        <AnimatePresence mode="wait">
          {tab === 'imaging' && (
            <motion.div key="imaging" variants={pageVariants} initial="initial" animate="animate" exit="exit" className="grid grid-cols-1 md:grid-cols-2 gap-6">
              <motion.div 
                whileHover={{ scale: 0.995 }} whileTap={{ scale: 0.98 }}
                className={`relative bg-card border rounded-2xl p-8 flex flex-col items-center justify-center min-h-[450px] cursor-pointer transition-colors overflow-hidden group ${isDragging ? 'border-foreground bg-muted' : 'border-border hover:border-muted-foreground/40'}`}
                onClick={() => fileInputRef.current?.click()} onDragOver={handleDragOver} onDragLeave={handleDragLeave} onDrop={handleDrop}
              >
                <input type="file" ref={fileInputRef} className="hidden" accept="image/*" onChange={(e) => e.target.files?.[0] && handleImageUpload(e.target.files[0])} />
                <AnimatePresence mode="wait">
                  {preview ? (
                    <motion.div key="preview" initial={{ opacity: 0, scale: 0.9 }} animate={{ opacity: 1, scale: 1 }} exit={{ opacity: 0, scale: 0.9 }} className="relative w-full h-full flex flex-col items-center justify-center">
                      <img src={preview} alt="Scan" className="max-h-[350px] w-full object-cover rounded-xl shadow-lg z-10" />
                      <AnimatePresence>
                        {loadingImg && (
                          <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} className="absolute inset-0 z-20 rounded-xl overflow-hidden pointer-events-none bg-background/20 backdrop-blur-[2px]">
                            <motion.div initial={{ top: '-10%' }} animate={{ top: '110%' }} transition={{ repeat: Infinity, duration: 1.5, ease: "linear" }} className="absolute left-0 w-full h-1 bg-foreground shadow-[0_0_15px_3px_rgba(255,255,255,0.7)]" />
                          </motion.div>
                        )}
                      </AnimatePresence>
                    </motion.div>
                  ) : (
                    <motion.div key="empty" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} className="flex flex-col items-center text-center z-10">
                      <motion.div animate={isDragging ? { y: -10, scale: 1.1 } : { y: 0, scale: 1 }} className="w-16 h-16 rounded-2xl bg-muted flex items-center justify-center mb-6 border border-border group-hover:bg-background transition-colors shadow-sm">
                        <Upload className={`w-7 h-7 transition-colors ${isDragging ? 'text-foreground' : 'text-muted-foreground'}`} />
                      </motion.div>
                      <span className="text-base font-medium mb-2 text-foreground">Upload visual scan</span>
                      <span className="text-sm text-muted-foreground max-w-[200px]">Drag and drop your image, or click to browse files.</span>
                    </motion.div>
                  )}
                </AnimatePresence>
              </motion.div>

              <div className="bg-card border border-border rounded-2xl p-8 lg:p-10 flex flex-col relative overflow-hidden">
                <div className="flex items-center justify-between mb-8 pb-4 border-b border-border">
                  <h3 className="text-sm font-medium text-foreground">Assessment Results</h3>
                  {loadingImg && <span className="text-xs uppercase tracking-widest text-muted-foreground animate-pulse">Analyzing</span>}
                </div>
                <AnimatePresence mode="wait">
                  {loadingImg ? (
                    <motion.div key="loading" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} className="flex-1 flex flex-col items-center justify-center">
                      <motion.div animate={{ rotate: 360 }} transition={{ repeat: Infinity, duration: 2, ease: "linear" }} className="mb-4">
                        <Activity className="w-8 h-8 text-muted-foreground" />
                      </motion.div>
                    </motion.div>
                  ) : imageResult ? (
                    <motion.div key="result" variants={containerVariants} initial="hidden" animate="show" className="flex-1 flex flex-col">
                      <motion.div variants={itemVariants} className="flex items-center justify-between mb-2">
                        <span className="text-xs font-bold text-muted-foreground uppercase tracking-widest flex items-center gap-1.5"><CheckCircle2 className="w-3.5 h-3.5" /> Primary Finding</span>
                        <span className="text-xs font-mono bg-foreground text-background px-2 py-0.5 rounded-md font-bold">{imageResult.confidence}%</span>
                      </motion.div>
                      <motion.h2 variants={itemVariants} className="text-4xl lg:text-5xl font-medium tracking-tight mb-10 text-foreground">{imageResult.class_name}</motion.h2>
                      <motion.div variants={itemVariants} className="mt-auto">
                        <h4 className="text-xs text-muted-foreground uppercase tracking-widest mb-5 flex items-center gap-2">Differential Breakdown</h4>
                        <div className="space-y-5">
                          {Object.entries(imageResult.all_probabilities).sort((a: any, b: any) => b[1] - a[1]).slice(0, 4).map(([label, prob]: any, idx) => (
                            <div key={label} className="text-sm group">
                              <div className="flex justify-between mb-2">
                                <span className={idx === 0 ? "text-foreground font-medium" : "text-muted-foreground group-hover:text-foreground transition-colors"}>{label}</span>
                                <span className="font-mono text-muted-foreground text-xs">{prob}%</span>
                              </div>
                              <div className="w-full bg-muted rounded-full h-1 overflow-hidden">
                                <motion.div initial={{ width: 0 }} animate={{ width: `${prob}%` }} transition={{ duration: 1, ease: [0.22, 1, 0.36, 1], delay: idx * 0.1 + 0.3 }} className={`h-full rounded-full ${idx === 0 ? 'bg-foreground' : 'bg-border'}`} />
                              </div>
                            </div>
                          ))}
                        </div>
                      </motion.div>
                    </motion.div>
                  ) : (
                    <motion.div key="no-data" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} className="flex-1 flex items-center justify-center">
                      <div className="text-center">
                        <AlertCircle className="w-8 h-8 text-border mx-auto mb-3" />
                        <span className="text-sm text-muted-foreground">Awaiting visual input</span>
                      </div>
                    </motion.div>
                  )}
                </AnimatePresence>
              </div>
            </motion.div>
          )}

          {tab === 'symptoms' && (
            <motion.div key="symptoms" variants={pageVariants} initial="initial" animate="animate" exit="exit" className="bg-card border border-border rounded-2xl p-8 lg:p-12 shadow-sm">
              <div className="mb-10">
                <h3 className="text-xl font-medium mb-2 text-foreground">Symptom Matrix</h3>
                <p className="text-muted-foreground text-sm">Select all currently presenting clinical indicators.</p>
              </div>
              <motion.div variants={containerVariants} initial="hidden" animate="show" className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-4 gap-3 lg:gap-4 mb-12">
                {Object.entries(SYMPTOMS).map(([key, label]) => {
                  const isActive = selectedSymptoms[key]
                  return (
                    <motion.button
                      variants={itemVariants} whileHover={{ scale: 1.02 }} whileTap={{ scale: 0.98 }} key={key} onClick={() => handleSymptomToggle(key)}
                      className={`relative overflow-hidden text-left px-5 py-4 rounded-xl text-sm transition-all duration-300 border shadow-sm ${isActive ? 'bg-foreground text-background border-foreground' : 'bg-muted border-border text-muted-foreground hover:border-muted-foreground/40 hover:text-foreground hover:bg-background'}`}
                    >
                      {isActive && <motion.div layoutId={`sym-pulse-${key}`} className="absolute inset-0 bg-white/10" initial={{ opacity: 0 }} animate={{ opacity: 1 }} />}
                      <span className="relative z-10 font-medium">{label}</span>
                    </motion.button>
                  )
                })}
              </motion.div>
              <div className="flex flex-col sm:flex-row items-center justify-between border-t border-border pt-8 gap-6">
                <div className="flex items-center gap-3">
                  <div className="w-10 h-10 rounded-full bg-muted flex items-center justify-center text-foreground font-mono text-sm font-bold border border-border">
                    {Object.values(selectedSymptoms).filter(Boolean).length}
                  </div>
                  <span className="text-xs text-muted-foreground uppercase tracking-widest font-medium">Active Indicators</span>
                </div>
                <motion.button 
                  whileHover={{ scale: 1.02 }} whileTap={{ scale: 0.98 }} onClick={analyzeSymptoms} disabled={Object.values(selectedSymptoms).filter(Boolean).length === 0 || loadingSym}
                  className="w-full sm:w-auto bg-foreground text-background px-8 py-3.5 rounded-xl text-sm font-bold hover:bg-foreground/90 transition-colors disabled:opacity-50 disabled:cursor-not-allowed flex items-center justify-center gap-3 shadow-md"
                >
                  {loadingSym ? <><Activity className="w-4 h-4 animate-spin" /> Processing</> : 'Generate Assessment'}
                </motion.button>
              </div>
              <AnimatePresence>
                {symptomResult && !loadingSym && (
                  <motion.div initial={{ opacity: 0, height: 0, y: 20 }} animate={{ opacity: 1, height: 'auto', y: 0 }} transition={{ type: 'spring', stiffness: 200, damping: 20 }} className="overflow-hidden mt-10">
                    <div className="bg-background border border-border p-8 rounded-xl flex flex-col md:flex-row items-start md:items-center justify-between gap-6 relative overflow-hidden shadow-sm">
                      <div className="relative z-10">
                        <span className="flex items-center gap-1.5 text-xs font-bold uppercase tracking-widest text-muted-foreground mb-3"><CheckCircle2 className="w-4 h-4 text-foreground" /> Assessment Complete</span>
                        <h2 className="text-3xl font-medium tracking-tight text-foreground">{symptomResult.prediction}</h2>
                      </div>
                      <div className="relative z-10 text-left md:text-right p-4 bg-muted/50 rounded-lg border border-border w-full md:w-auto">
                        <p className="text-xs text-muted-foreground mb-1 uppercase tracking-wider font-bold">Recommended Action</p>
                        <p className="text-sm font-medium text-foreground">Requires clinical review</p>
                      </div>
                    </div>
                  </motion.div>
                )}
              </AnimatePresence>
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </div>
  )
}
