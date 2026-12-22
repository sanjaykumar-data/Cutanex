import {useState,useRef,useEffect} from 'react'
const labels=['Melanoma','Melanocytic nevus','Basal cell carcinoma','Actinic keratosis','Benign keratosis','Dermatofibroma','Vascular lesion','Squamous cell carcinoma']
type Photo={image:string,id:string,warning:string}
export default function ResearchResult({item}:{item:Photo|null}){
  const predict=useRef<null|((image:string)=>Promise<number[]>)>(null)
  const [pending,setPending]=useState('')
  const [error,setError]=useState('')
  const [confirmed,setConfirmed]=useState(false)
  const [results,setResults]=useState<Record<string,number[]>>({})
  useEffect(()=>{setConfirmed(false);setError('')},[item?.id])
  async function open(file?:File){
    if(!file)return
    setError('');setPending('Verifying model…')
    try{predict.current=await (await import('./researchModel')).loadModel(file)}
    catch(e){setError(e instanceof Error&&/original|verification/.test(e.message)?e.message:'Could not load the local model. Check your connection and try a current browser.')}
    finally{setPending('')}
  }
  async function run(){
    if(!item||!confirmed||!predict.current||item.warning)return
    setPending('Comparing image…');setError('')
    try{
      const values=await predict.current(item.image)
      setResults(old=>({...old,[item.id]:values}))
    }catch{setError('No scores available. Try a smaller image or reopen the model.')}
    finally{setPending('')}
  }
  const ranks=item&&results[item.id]?.map((score,i)=>({score,label:labels[i]})).sort((a,b)=>b.score-a.score)
  return <div className="space-y-3 border-t border-border py-4">
    <h3 className="font-medium">Research result</h3>
    <p className="text-zinc-400">For de-identified dermoscopy samples only. This model cannot identify a disease in a personal photo or rule out cancer. Consult a dermatologist for a skin concern.</p>
    {!predict.current&&<><p>Load your private <strong>CutaneX-Research.onnx</strong> file once per session. It stays on this device.</p>
    <label className="inline-block rounded-lg border border-zinc-600 px-4 py-2 cursor-pointer focus-within:ring-2">Load research model<input className="sr-only" type="file" accept=".onnx" disabled={!!pending} onChange={e=>{void open(e.target.files?.[0]);e.target.value=''}}/></label></>}
    {predict.current&&!item&&<p>Model ready. Choose a research image.</p>}
    {item&&predict.current&&!ranks&&(item.warning?<p className="text-amber-200">No result. Check the image quality above.</p>:<>
      <label className="flex gap-2"><input type="checkbox" checked={confirmed} onChange={e=>setConfirmed(e.target.checked)}/>This is an authorized, de-identified dermoscopy sample.</label>
      <button className="bg-white text-black font-medium rounded-lg px-4 py-2 disabled:opacity-40" disabled={!!pending||!confirmed} onClick={run}>Run analysis</button>
    </>)}
    {pending&&<p role="status">{pending}</p>}
    {error&&<p role="alert" className="text-amber-200">{error}</p>}
    {ranks&&<div role="status" className="space-y-2 rounded-xl bg-black p-4">
      <p className="font-medium">Top three model scores</p>
      {ranks.slice(0,3).map(r=><div key={r.label} className="flex justify-between gap-2"><span>{r.label}</span><span>{(100*r.score).toFixed(1)}%</span></div>)}
      <p className="text-amber-200">No diagnosis. Scores compare only eight classes and are not disease probabilities. The model always ranks these classes, even for unrelated images.</p>
      <p className="text-xs text-zinc-400">MobileNetV4 · 71.57% on reused test features · no independent clinical validation</p>
    </div>}
  </div>
}
