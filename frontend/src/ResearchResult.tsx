import {useState,useRef,useEffect} from 'react'
import {ImageOff} from 'lucide-react'
const labels=['Melanoma','Melanocytic nevus','Basal cell carcinoma','Actinic keratosis','Benign keratosis','Dermatofibroma','Vascular lesion','Squamous cell carcinoma']
type Photo={image:string,id:string,warning:string}
export default function ResearchResult({item,onChoose}:{item:Photo|null,onChoose:()=>void}){
  const active=useRef<AbortController|null>(null)
  useEffect(()=>()=>active.current?.abort(),[])
  const [source,setSource]=useState('')
  const [noMatch,setNoMatch]=useState(false)
  const [pending,setPending]=useState(false)
  const [error,setError]=useState('')
  const [allowed,setAllowed]=useState('')
  const [results,setResults]=useState<Record<string,number[]>>({})
  const confirmed=!!item && allowed===item.id
  async function run(){
    if(source!=='reference'||!item||!confirmed||item.warning||pending)return
    setPending(true);setError('')
    const controller=new AbortController()
    active.current=controller
    const timeout=setTimeout(()=>controller.abort(),60000)
    try{
      const encoded=atob(item.image.split(',')[1])
      const body=Uint8Array.from(encoded,ch=>ch.charCodeAt(0))
      const r=await fetch('/api/research/scan',{method:'POST',credentials:'same-origin',headers:{'Content-Type':'image/jpeg','X-Research-Consent':'yes'},body,signal:controller.signal})
      const data=await r.json().catch(()=>({}))
      if(r.status===422 && (r.headers.get('X-Scan-Status')==='no-reference-match' || data.detail?.startsWith?.('Unable to classify. No close match'))){
        setNoMatch(true)
        return
      }
      if(!r.ok)throw Error(r.status===401?'Session expired. Sign in again.':typeof data.detail==='string'?data.detail:'Server unavailable. Try again.')
      if(!Array.isArray(data.scores)||data.scores.length!==8||!data.scores.every((v:number)=>Number.isFinite(v)&&v>=0&&v<=1)||Math.abs(data.scores.reduce((a:number,b:number)=>a+b,0)-1)>.001)throw Error('Invalid model response.')
      setResults(old=>({...old,[item.id]:data.scores}))
    }catch(e){setError(e instanceof Error&&e.name!=='AbortError'?e.message:'Request timed out. Please try again.')}
    finally{active.current=null;clearTimeout(timeout);setPending(false)}
  }
  if(item&&noMatch)return <div className="border-t border-border py-4">
    <div className="rounded-xl border border-zinc-700 bg-black p-4 space-y-3">
      <div role="status" className="space-y-2">
        <h3 className="flex items-center gap-2 text-base font-semibold"><ImageOff size={18} aria-hidden="true" className="text-amber-200"/>Outside the reference set</h3>
        <p className="text-zinc-300">This demo checks for copies of known Fed-ISIC images. A new skin photo can fail this check even when it clearly shows a skin condition.</p>
        <p className="text-amber-200">No disease assessment was made. This does not rule out a skin condition.</p>
      </div>
      <button type="button" onClick={onChoose} className="w-full rounded-lg bg-white py-3 px-3 text-sm font-medium text-black">Choose another research image</button>
    </div>
  </div>
  if(item && source!=='reference')return <div className="space-y-3 border-t border-border py-4">
    <label className="block font-medium" htmlFor="image-source">What type of image is this?</label>
    <select id="image-source" value={source} onChange={e=>setSource(e.target.value)}
      className="w-full rounded-lg border border-zinc-700 bg-black p-3 text-white">
      <option value="">Select image type</option>
      <option value="photo">Skin photo or rash</option>
      <option value="reference">Fed-ISIC dermoscopy sample</option>
      <option value="other">Other image or unsure</option>
    </select>
    {source && <div role="status" className="rounded-xl bg-black p-4 space-y-2">
      <h3 className="font-medium">{source==='photo'?'Skin photo · Quality check only':'Image type unverified'}</h3>
      <p className="text-zinc-300">{source==='photo'
        ? 'CutaneX can check photo size and brightness. It cannot identify a rash or diagnose a new skin photo.'
        : 'CutaneX cannot determine whether this image shows skin. Only known Fed-ISIC samples can run the demo.'}</p>
      <p className="text-amber-200">This check runs on your device. It does not assess disease.</p>
      <button type="button" className="underline" onClick={onChoose}>Choose another image</button>
    </div>}
  </div>
  const ranks=item&&results[item.id]?.map((score,i)=>({score,label:labels[i]})).sort((a,b)=>b.score-a.score)
  return <div className="space-y-3 border-t border-border py-4">
    <h3 className="font-medium">Reference demo</h3>
    {item&&!pending&&!ranks&&<button type="button" className="underline" onClick={()=>{setAllowed('');setSource('');setError('')}}>Change image type</button>}
    <p className="text-zinc-400">The server checks for a close match to a Fed-ISIC dermoscopy sample before scoring. This model cannot identify a disease in a personal photo or rule out cancer. Consult a dermatologist for a skin concern.</p>
    {!item&&<p>Choose an image to check its quality and available research options.</p>}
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
