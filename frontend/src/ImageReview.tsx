import ResearchResult from './ResearchResult'
import {useRef,useState} from 'react'
import {Upload, Trash2, Download, Lock, Sun, Scan, CircleCheck, CircleAlert, RefreshCw} from 'lucide-react'

type Entry={image:string,width:number,height:number,brightness:number,id:string,warning:string}
export async function inspect(file:File):Promise<Entry>{
  if(!['image/png','image/jpeg','image/webp'].includes(file.type)||!file.size||file.size>10*1024*1024)
    throw Error('Choose a JPEG, PNG or WebP image up to 10 MB.')
  const bitmap=await createImageBitmap(file).catch(()=>{throw Error('Cannot read this image. Try another file.')})
  try {
    const {width,height}=bitmap
    if(width*height>32000000) throw Error('Choose a smaller photo (up to 32 megapixels).')
    const canvas=document.createElement('canvas')
    const scale=Math.min(1,1280/Math.max(width,height))
    canvas.width=Math.max(1,Math.round(width*scale))
    canvas.height=Math.max(1,Math.round(height*scale))
    const ctx=canvas.getContext('2d',{willReadFrequently:true})!
    ctx.fillStyle='white'
    ctx.fillRect(0,0,canvas.width,canvas.height)
    ctx.drawImage(bitmap,0,0,canvas.width,canvas.height)
    const pixels=ctx.getImageData(0,0,canvas.width,canvas.height).data
    let total=0
    for(let i=0;i<pixels.length;i+=4)total+=.2126*pixels[i]+.7152*pixels[i+1]+.0722*pixels[i+2]
    const brightness=Math.round(total/(pixels.length/4)/2.55)
    const image=canvas.toDataURL('image/jpeg',.94)
    const id=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',new TextEncoder().encode(image))),v=>v.toString(16).padStart(2,'0')).join('')
    const warning=[Math.min(canvas.width,canvas.height)<224?'Choose a larger or less narrow photo. Both sides need at least 224 pixels after resizing.':'',brightness<15?'The photo is very dark. Try more even lighting.':brightness>94?'The photo is very bright. Try softer lighting.':''].filter(Boolean).join(' ')
    return {image,id,width,height,brightness,warning}
  }finally{bitmap.close()}
}

export default function ImageReview(){
  const picker=useRef<HTMLInputElement>(null)
  const request=useRef(0)
  const [item,setItem]=useState<Entry|null>(null)
  const [queue,setQueue]=useState<Entry[]>([])
  const [note,setNote]=useState('')
  const [consent,setConsent]=useState(false)
  const [busy,setBusy]=useState(false)
  async function choose(files:FileList|null){
    if(!files?.length)return
    const key=++request.current
    setNote(''); setItem(null);setConsent(false);setBusy(true)
    try{
      if(files.length!==1)throw Error('Choose one image at a time.')
      const entry=await inspect(files[0])
      if(key===request.current)setItem(entry)
    }catch(e){if(key===request.current)setNote(e instanceof Error?e.message:'Could not open this file.')}
    finally{if(key===request.current)setBusy(false)}
  }
  function add(){
    if(!item||!consent)return
    if(queue.some(q=>q.id===item.id)){setNote('This image is already in the review queue.');return}
    if(queue.length>=10){setNote('Export and clear the 10 queued images first.');return}
    setQueue([...queue,item]);setConsent(false);setNote('Added to local review. Export before leaving this tab.')
  }
  function save(){
    const url=URL.createObjectURL(new Blob([JSON.stringify({format:'cutanex-review-v1',status:'unverified',images:queue})],{type:'application/json'}))
    const a=document.createElement('a')
    a.href=url;a.download='cutanex-review.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),30000)
  }
  const pick=()=>picker.current?.click()
  return <>
    <section className="rounded-2xl border border-border bg-card p-5 sm:p-8"
      onDragOver={e=>e.preventDefault()} onDrop={e=>{e.preventDefault();void choose(e.dataTransfer.files)}}>
      <input ref={picker} hidden type="file" accept="image/png,image/jpeg,image/webp" onChange={e=>{void choose(e.target.files);e.target.value=''}}/>
      <h2 className="text-2xl font-semibold tracking-tight">{item?'Photo quality':'Check a photo'}</h2>
      <p className="mt-2 mb-5 text-zinc-300">CutaneX checks size and brightness. It cannot identify a rash or diagnose a skin condition.</p>
      {!item?<div className="rounded-xl border border-dashed border-zinc-600 bg-black text-center p-6 sm:p-12">
        <Upload className="mx-auto mb-5 text-zinc-300" size={30} aria-hidden="true"/>
        <button type="button" onClick={pick} disabled={busy} className="rounded-lg px-7 py-3 bg-white text-black font-semibold hover:bg-zinc-200">{busy?'Checking photo…':'Choose photo'}</button>
        <p className="mt-4 text-sm text-zinc-400">Or drop one JPEG, PNG or WebP here · Up to 10 MB</p>
        {note&&<p role="alert" className="mt-3 text-amber-200">{note}</p>}
      </div>:<div className="grid gap-5 md:grid-cols-2 md:gap-8 items-center">
        <img className="w-full h-44 md:h-72 rounded-xl bg-black object-contain" alt="Selected photo" src={item.image}/>
        <div>
          <div role="status" aria-live="polite">
            <div className="flex gap-2 items-center font-semibold text-lg">
              {item.warning?<CircleAlert size={20} className="text-amber-300"/>:<CircleCheck size={20} className="text-emerald-300"/>}
              {item.warning?'Check photo quality':'Photo check complete'}
            </div>
            {item.warning&&<p className="mt-2 text-amber-200">{item.warning}</p>}
            <dl className="my-4 divide-y divide-zinc-800">
              <div className="flex flex-wrap items-center justify-between gap-2 py-3"><dt className="flex gap-2 items-center text-zinc-300"><Scan size={18}/>Image size</dt><dd className="font-medium">{item.width} × {item.height} px</dd></div>
              <div className="flex flex-wrap items-center justify-between gap-2 py-3"><dt className="flex gap-2 items-center text-zinc-300"><Sun size={18}/>Brightness</dt><dd className="font-medium">{item.brightness}%</dd></div>
            </dl>
          </div>
          <div className="flex gap-2 flex-wrap">
            <button type="button" onClick={pick} className="flex gap-2 justify-center items-center flex-1 rounded-lg text-sm sm:text-base px-2 py-3 bg-white text-black font-medium"><RefreshCw size={16}/>Change photo</button>
            <button type="button" onClick={()=>{setItem(null);setNote('');setConsent(false)}} className="rounded-lg border border-zinc-600 text-sm sm:text-base px-3 py-3">Remove</button>
          </div>
        </div>
      </div>}
      <p className="mt-5 flex items-start gap-2 text-sm text-zinc-400"><Lock size={16} className="shrink-0 mt-0.5"/>Photo checks run on your device. No automatic upload.</p>
    </section>
    <section className="text-sm rounded-xl border border-border bg-card px-5 sm:px-8">
      <details key={item?.id||'empty'}>
        <summary className="cursor-pointer font-medium py-4">Research demo · Fed-ISIC samples only</summary>
        {item?<ResearchResult item={item} onChoose={pick}/>:<p className="pb-4 text-zinc-300">Choose a de-identified Fed-ISIC research sample above to compare model scores. Personal photos are unsupported.</p>}
      </details>
      <details className="border-t border-border space-y-3">
      <summary className="cursor-pointer font-medium py-4">Local review list · {queue.length}/10</summary>
      {item&&<>
      <label className="flex gap-2 text-sm text-zinc-300 items-start"><input className="mt-1" type="checkbox" checked={consent} onChange={e=>setConsent(e.target.checked)}/>I have permission to keep a de-identified copy in this review list.</label>
      {queue.some(q=>q.id===item.id)?<p>In review queue</p>:<button onClick={add} disabled={!consent} className="rounded-lg bg-white text-black text-sm font-medium px-4 py-3 disabled:opacity-40">Add to review queue</button>}</>}

      {item&&<p role="status" className="text-sm text-amber-200">{note}</p>}
      <p className="text-zinc-400 mb-3">This list stays on this device while you switch tools. Export before refreshing, signing out or leaving. The JSON includes JPEG copies up to 1280 px without original metadata. Keep it private. Images need expert labels before training.</p>
      {queue.map((q,i)=><div key={q.id} className="flex items-center gap-3 py-2"><img className="size-10 object-cover rounded" alt="" src={q.image}/><button className="underline text-left" onClick={()=>{++request.current;setBusy(false);setItem(q);setConsent(false);setNote('')}}>Open image {i+1} · Unverified</button><button aria-label={'Remove image '+(i+1)} className="ml-auto p-2" onClick={()=>{setQueue(queue.filter(x=>x.id!==q.id));setNote('')}}><Trash2 size={16}/></button></div>)}
      {queue.length>0&&<div className="flex gap-5 mt-4"><button className="flex gap-2 items-center underline" onClick={save}><Download size={15}/>Export review JSON</button><button onClick={()=>{setQueue([]);setNote('')}}>Clear queue</button></div>}
      </details>
    </section>
  </>
}
