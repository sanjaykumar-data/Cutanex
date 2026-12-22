import {useState} from 'react'
const labels=['Melanoma','Melanocytic nevus','Basal cell carcinoma','Actinic keratosis','Benign keratosis','Dermatofibroma','Vascular lesion','Squamous cell carcinoma']
type Photo={image:string,id:string,warning:string}
export default function ResearchResult({item}:{item:Photo|null}){
  const [pending,setPending]=useState(false)
  const [error,setError]=useState('')
  const [allowed,setAllowed]=useState('')
  const [results,setResults]=useState<Record<string,number[]>>({})
  const confirmed=!!item && allowed===item.id
  async function run(){
    if(!item||!confirmed||item.warning||pending)return
    setPending(true);setError('')
    const controller=new AbortController()
    const timeout=setTimeout(()=>controller.abort(),60000)
    try{
      const encoded=atob(item.image.split(',')[1])
      const body=Uint8Array.from(encoded,ch=>ch.charCodeAt(0))
      const r=await fetch('/api/research/scan',{method:'POST',credentials:'same-origin',headers:{'Content-Type':'image/jpeg','X-Research-Consent':'yes'},body,signal:controller.signal})
      const data=await r.json().catch(()=>({}))
      if(!r.ok)throw Error(r.status===401?'Session expired. Sign in again.':typeof data.detail==='string'?data.detail:'Server unavailable. Try again.')
      if(!Array.isArray(data.scores)||data.scores.length!==8||!data.scores.every(Number.isFinite))throw Error('Invalid model response.')
      setResults(old=>({...old,[item.id]:data.scores}))
    }catch(e){setError(e instanceof Error&&e.name!=='AbortError'?e.message:'Request timed out. Please try again.')}
    finally{clearTimeout(timeout);setPending(false)}
  }
  const ranks=item&&results[item.id]?.map((score,i)=>({score,label:labels[i]})).sort((a,b)=>b.score-a.score)
  return <div className="space-y-3 border-t border-border py-4">
    <h3 className="font-medium">Research result</h3>
    <p className="text-zinc-400">The server checks for a close match to a Fed-ISIC dermoscopy sample before scoring. This model cannot identify a disease in a personal photo or rule out cancer. Consult a dermatologist for a skin concern.</p>
    {!item&&<p>Choose a research image to get server results.</p>}
    {item&&!ranks&&(item.warning?<p className="text-amber-200">No result. Check the image quality above.</p>:<>
      <label className="flex gap-2 items-start"><input className="mt-1" type="checkbox" checked={confirmed} disabled={pending} onChange={e=>{setAllowed(e.target.checked?item.id:'');setError('')}}/>I have permission to send this de-identified dermoscopy image to the CutaneX server for research analysis.</label>
      <p className="text-xs text-zinc-400">Only Run analysis sends a resized JPEG. The app does not save the image or add it to training.</p>
      <button className="bg-white text-black font-medium rounded-lg px-4 py-3 w-full disabled:opacity-40" disabled={pending||!confirmed} onClick={run}>{pending?'Analyzing on server…':'Run analysis'}</button>
    </>)}
    {error&&confirmed&&<p role="alert" className="text-amber-200">{error}</p>}
    {ranks&&<div role="status" className="space-y-2 rounded-xl bg-black p-4">
      <p className="font-medium">Reference match · Top three model scores</p>
      {ranks.slice(0,3).map(r=><div key={r.label} className="flex justify-between gap-2"><span>{r.label}</span><span>{r.score.toFixed(3)}</span></div>)}
      <p className="text-amber-200">No diagnosis. Scores compare only eight classes and are not disease probabilities. A reference match is approximate. Scores range from 0 to 1.</p>
      <p className="text-xs text-zinc-400">MobileNetV4 · 71.57% on reused test features · no independent clinical validation</p>
    </div>}
  </div>
}
