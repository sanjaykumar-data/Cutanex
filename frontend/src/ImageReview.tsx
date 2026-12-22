import ResearchResult from './ResearchResult'
import {useRef,useState} from 'react'
import {Upload, Trash2, Download} from 'lucide-react'

type Entry={image:string,width:number,height:number,brightness:number,id:string,warning:string}
async function inspect(file:File):Promise<Entry>{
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
    const warning=[Math.min(canvas.width,canvas.height)<224?'The resized image is below 224 px on one side. Choose a less narrow image.':'',brightness<15?'Very dark image.':brightness>94?'Very bright image.':''].filter(Boolean).join(' ')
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
  return <>
    <section className="bg-card border border-border rounded-2xl p-6 flex flex-col gap-4">
      <h2 className="font-medium">Visual Scan</h2>
      <input ref={picker} hidden type="file" accept="image/png,image/jpeg,image/webp" onChange={e=>{void choose(e.target.files); e.target.value=''}}/>
      <button type="button" onClick={()=>picker.current?.click()} onDragOver={e=>e.preventDefault()} onDrop={e=>{e.preventDefault();void choose(e.dataTransfer.files)}}
        className="flex flex-col gap-3 items-center justify-center min-h-[220px] w-full rounded-xl border border-dashed border-zinc-600 hover:border-white p-4 bg-black cursor-pointer">
        {item?<img className="max-h-60 max-w-full object-contain" alt="Selected research image" src={item.image}/>:<Upload size={26}/>}
        <span className="rounded-lg px-5 py-2 bg-white text-black text-sm font-medium">{busy?'Checking…':item?'Choose another image':'Choose image'}</span>
        <span className="text-xs text-zinc-400">or drop a JPEG, PNG or WebP here · Up to 10 MB</span>
      </button>
      {item&&<><button className="underline text-sm self-start" onClick={()=>{setItem(null);setNote('');setConsent(false)}}>Remove preview</button>
      </>}
      {!item&&<p role="alert" className="text-sm text-amber-200">{note}</p>}
    </section>
    <section className="bg-card border border-border rounded-2xl p-6 text-sm">
      <h2 className="font-medium pb-4 border-b border-border">Image checks</h2>
      {item?<div className="py-4 space-y-3"><p>Original size · {item.width} × {item.height} px</p><p>Average brightness · {item.brightness}%</p><p className="text-zinc-300">{item.warning||'Image decoded successfully.'}</p></div>:<p className="py-5 text-zinc-400">Choose an image to check its dimensions and brightness on this device.</p>}
      <ResearchResult key={item?.id} item={item} onChoose={()=>picker.current?.click()}/>
      <details className="border-t border-border space-y-3">
      <summary className="cursor-pointer font-medium py-4">Optional review list · {queue.length}/10</summary>
      {item&&<>
      <label className="flex gap-2 text-sm text-zinc-300 items-start"><input className="mt-1" type="checkbox" checked={consent} onChange={e=>setConsent(e.target.checked)}/>I have permission to keep a de-identified copy in this review list.</label>
      {queue.some(q=>q.id===item.id)?<p>In review queue</p>:<button onClick={add} disabled={!consent} className="rounded-lg bg-white text-black text-sm font-medium py-3 disabled:opacity-40">Add to review queue</button>}</>}

      {item&&<p role="status" className="text-sm text-amber-200">{note}</p>}
      <p className="text-zinc-400 mb-3">This list stays on this device while you switch tools. Export before refreshing, signing out or leaving. The JSON includes JPEG copies up to 1280 px without original metadata. Keep it private. Images need expert labels before training.</p>
      {queue.map((q,i)=><div key={q.id} className="flex items-center gap-3 py-2"><img className="size-10 object-cover rounded" alt="" src={q.image}/><button className="underline text-left" onClick={()=>{++request.current;setBusy(false);setItem(q);setConsent(false);setNote('')}}>Open image {i+1} · Unverified</button><button aria-label={'Remove image '+(i+1)} className="ml-auto p-2" onClick={()=>{setQueue(queue.filter(x=>x.id!==q.id));setNote('')}}><Trash2 size={16}/></button></div>)}
      {queue.length>0&&<div className="flex gap-5 mt-4"><button className="flex gap-2 items-center underline" onClick={save}><Download size={15}/>Export review JSON</button><button onClick={()=>{setQueue([]);setNote('')}}>Clear queue</button></div>}
      </details>
    </section>
  </>
}
