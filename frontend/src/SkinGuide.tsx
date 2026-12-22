import {useRef,useState} from 'react'
import {Camera, Check, ShieldCheck, AlertTriangle, Download} from 'lucide-react'
import {inspect} from './ImageReview'

const signs=[
 ['Breathing or swallowing difficulty','மூச்சு விட அல்லது விழுங்கச் சிரமம்'],
 ['Swollen lips, tongue or eyes','உதடு, நாக்கு அல்லது கண்களில் வீக்கம்'],
 ['Fever or feeling unwell','காய்ச்சல் அல்லது உடல்நலக் குறைவு'],
 ['Spreading quickly','வேகமாகப் பரவுகிறது'],
 ['Blisters or open sores','கொப்புளங்கள் அல்லது புண்கள்'],
 ['Pain or burning','வலி அல்லது எரிச்சல்'],
 ['Pus, warmth or swelling','சீழ், சூடு அல்லது வீக்கம்'],
 ['Near eyes, mouth or genitals','கண், வாய் அல்லது பிறப்புறுப்பு அருகில்'],
 ['Covers most of the body','உடலின் பெரும்பகுதியில் உள்ளது'],
 ['Itching','அரிப்பு'],
 ['Dry or flaky skin','வறட்சி அல்லது தோல் உரிதல்'],
 ['Other or unsure','வேறு அறிகுறி அல்லது தெரியவில்லை']
]
export default function SkinGuide({ta}:{ta:boolean}){
 const t=(en:string,tm:string)=>ta?tm:en
 const [selected,setSelected]=useState<number[]>([])
 const [photo,setPhoto]=useState('')
 const [failed,setFailed]=useState(false)
 const [busy,setBusy]=useState(false)
 const [when,setWhen]=useState('')
 const request=useRef(0)
 const picker=useRef<HTMLInputElement>(null)
 async function choose(file?:File){
   if(!file)return
   const key=++request.current
   setPhoto('');setFailed(false);setBusy(true)
   try{
     const data=await inspect(file)
     if(key===request.current)setPhoto(data.image)
   }catch{if(key===request.current)setFailed(true)}
   finally{if(key===request.current)setBusy(false)}
 }
 function clear(){
   ++request.current
   setSelected([]);setWhen('');setBusy(false);setPhoto('');setFailed(false)
 }
 const emergency=selected.some(i=>i<2)
 const urgent=selected.some(i=>i>=2&&i<=8)
 const title=emergency?t('Get emergency help now','உடனே அவசர உதவி பெறுங்கள்'):urgent?t('Seek medical care today','இன்றே மருத்துவரை அணுகுங்கள்'):t('Discuss this with a clinician','மருத்துவரிடம் ஆலோசனை பெறுங்கள்')
 const help=emergency?t('Call your local emergency number now. Do not wait for a photo or an online result.','உடனே உள்ளூர் அவசர உதவி எண்ணை அழைக்கவும். படத்துக்காகவோ முடிவுக்காகவோ காத்திருக்க வேண்டாம்.'):urgent?t('Contact a doctor or urgent care service today. Show how the rash has changed and mention when it started.','இன்றே மருத்துவரை அணுகி, தோல் மாற்றம் எப்போது தொடங்கியது, எப்படிப் பரவியது என்று கூறுங்கள்.'):t('A photo and symptom list cannot rule out illness. Ask a clinician to examine the area, especially if symptoms persist or worsen.','படத்தையும் அறிகுறிகளையும் மட்டும் வைத்து நோய் இல்லை என்று சொல்ல முடியாது. அறிகுறிகள் தொடர்ந்தால் அல்லது அதிகரித்தால் மருத்துவரை அணுகுங்கள்.')
 const durations=[['Today','இன்று'],['1–3 days ago','1–3 நாட்களுக்கு முன்'],['4–7 days ago','4–7 நாட்களுக்கு முன்'],['Over a week ago','ஒரு வாரத்திற்கு முன்பே']]
 const names=selected.map(i=>signs[i][Number(ta)]).join(', ')
 function save(){
   const lines=[t('Skin symptoms I reported','நான் குறிப்பிட்ட அறிகுறிகள்'),names,when?durations[Number(when)][Number(ta)]:'',title,help,t('Symptoms only. No diagnosis or image analysis.','அறிகுறிகள் மட்டுமே. நோயறிதல் அல்லது படப் பகுப்பாய்வு செய்யப்படவில்லை.')]
   const url=URL.createObjectURL(new Blob([lines.join('\n')],{type:'text/plain;charset=utf-8'}))
   const a=document.createElement('a')
   a.href=url;a.download='CutaneX-notes.txt';a.click()
   setTimeout(()=>URL.revokeObjectURL(url),30000)
 }
 return <section lang={ta?'ta':'en'} className="space-y-4">
   <div className="bg-card border border-border rounded-2xl p-5 sm:p-7">
    <h2 className="text-xl sm:text-2xl font-semibold">{t('What symptoms do you have?','உங்களுக்கு என்ன அறிகுறிகள் உள்ளன?')}</h2>
    <p className="text-zinc-300 mt-2 leading-relaxed">{t('Tap all that apply for guidance. CutaneX cannot diagnose a rash from a photo.','பொருந்தும் அறிகுறிகளைத் தேர்வு செய்யுங்கள். படத்திலிருந்து நோயைக் கண்டறிய முடியாது.')}</p>
    <p className="text-sm leading-relaxed text-rose-200 mt-4 flex gap-2"><AlertTriangle className="shrink-0 mt-0.5" size={17}/>{t('Trouble breathing or swallowing, or swelling of lips, tongue or eyes? Get emergency help now.','மூச்சு விடவோ விழுங்கவோ சிரமமா? உதடு, நாக்கு அல்லது கண்களில் வீக்கமா? உடனே அவசர உதவி பெறுங்கள்.')}</p>
    <div className="grid md:grid-cols-2 gap-5 mt-5">
     <div>
      {selected.length>0&&<button onClick={()=>document.getElementById('care-note')?.scrollIntoView({block:'center'})} className={'sticky top-2 z-10 mb-3 md:hidden text-left w-full py-3 px-3 rounded-lg font-semibold '+(emergency?'bg-rose-200 text-black':urgent?'bg-amber-200 text-black':'bg-zinc-200 text-black')}>{title} ↓</button>}
      <div className="flex flex-wrap gap-2">{signs.map((s,i)=>{
       const on=selected.includes(i)
       return <button key={i} type="button" aria-pressed={on} onClick={()=>setSelected(old=>old.includes(i)?old.filter(v=>v!==i):[...old,i])} className={'text-left inline-flex items-center gap-2 min-h-11 rounded-xl border px-3 py-2 text-sm leading-relaxed '+(on?'bg-white text-black border-white':'bg-black border-zinc-700 hover:border-zinc-400')}>{on&&<Check size={16} className="shrink-0"/>}{s[Number(ta)]}</button>
      })}</div>
      {selected.length>0&&<button className="text-sm underline py-3 text-zinc-300" onClick={clear}>{t('Clear everything','அனைத்தையும் அழிக்கவும்')}</button>}
     </div>
     <div className="space-y-4">
      <div id="care-note" role={emergency?'alert':'status'} aria-live={emergency?'assertive':'polite'} className={'rounded-xl border p-4 space-y-3 '+(emergency?'border-rose-400 bg-rose-950/40':urgent?'border-amber-400 bg-amber-950/30':'border-zinc-700 bg-black')}>
       <h3 className="font-semibold text-lg">{selected.length?title:t('Next steps','அடுத்து என்ன செய்வது?')}</h3>
       <p className="text-zinc-200 leading-relaxed">{selected.length?help:t('Select a symptom to see when to seek care. A photo is optional.','மருத்துவரை எப்போது அணுக வேண்டும் என்பதை அறிய அறிகுறியைத் தேர்வு செய்யுங்கள். படம் தேவையில்லை.')}</p>
       {selected.length>0&&<p className="text-sm text-zinc-300">{t('Based on your selections only','நீங்கள் தேர்வு செய்தவற்றின் அடிப்படையில் மட்டும்')} · {names}</p>}
       <a href="https://www.aad.org/public/everyday-care/itchy-skin/rash/rash-101" target="_blank" rel="noreferrer" className="inline-block underline text-xs text-zinc-400">American Academy of Dermatology ↗</a>
      </div>
      {!emergency&&<>
       <label className="block text-sm">{t('When did it start?','எப்போது தொடங்கியது?')}
        <select className="w-full rounded-lg bg-black border border-zinc-700 p-3 mt-2" value={when} onChange={e=>setWhen(e.target.value)}><option value="">{t('Optional','விருப்பம்')}</option>{durations.map((d,i)=><option key={i} value={String(i)}>{d[Number(ta)]}</option>)}</select>
       </label>
       <input hidden type="file" ref={picker} accept="image/jpeg,image/png,image/webp" onChange={e=>{void choose(e.target.files?.[0]);e.target.value=''}}/>
       {photo&&<img src={photo} alt={t('Private preview','தனிப்பட்ட படம்')} className="h-44 rounded-lg w-full object-contain bg-black"/>}
       <div className="flex gap-2"><button type="button" className="flex items-center justify-center flex-1 gap-2 rounded-xl border border-zinc-600 py-3 text-sm" onClick={()=>picker.current?.click()}><Camera size={18}/>{busy?t('Opening…','திறக்கிறது…'):photo?t('Change photo','படத்தை மாற்று'):t('Add photo for reference','பார்வைக்குப் படம் சேர்க்கவும்')}</button>
       {photo&&<button className="text-sm underline" onClick={()=>setPhoto('')}>{t('Remove','நீக்கு')}</button>}</div>
       {failed&&<p role="alert">{t('Choose a readable JPEG, PNG or WebP up to 10 MB and 32 megapixels.','10 MB மற்றும் 32 மெகாபிக்சலுக்குள் உள்ள JPEG, PNG அல்லது WebP படத்தைத் தேர்வு செய்யவும்.')}</p>}
       {selected.length>0&&<button onClick={save} className="bg-white text-black rounded-xl flex items-center justify-center gap-2 py-3 px-3 font-medium w-full"><Download size={17}/>{t('Save notes for doctor','மருத்துவருக்கான குறிப்பைப் பதிவிறக்கு')}</button>}
      </>}
      <p className="text-zinc-400 flex gap-2 text-sm leading-relaxed"><ShieldCheck size={18} className="shrink-0"/>{t('Your answers and photo stay on this device. Saved notes contain text only.','பதில்களும் படமும் இந்தச் சாதனத்திலேயே இருக்கும். பதிவிறக்கத்தில் உரை மட்டுமே இருக்கும்.')}</p>
     </div>
    </div>
   </div>
 </section>
}
