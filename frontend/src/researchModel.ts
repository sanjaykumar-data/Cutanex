import mjs from '../node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.mjs?url'
import * as ort from 'onnxruntime-web/wasm'
import wasm from '../node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.wasm?url'

ort.env.wasm.numThreads=1
ort.env.wasm.wasmPaths={mjs:new URL(mjs,location.href).href,wasm:new URL(wasm,location.href).href}
export async function loadModel(file:File){
  if(file.size!==12963837)throw Error('Choose the original CutaneX-Research.onnx file.')
  const bytes=await file.arrayBuffer()
  const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),n=>n.toString(16).padStart(2,'0')).join('')
  if(hash!=='05311cd564810855aed6dc3dfb2c73eb136b6a1dcf9915853d63786d10791107')throw Error('Model verification failed. Select the original file.')
  const session=await ort.InferenceSession.create(bytes,{executionProviders:['wasm']})
  return async (image:string)=>{
    const img=new Image()
    img.src=image
    await img.decode()
    const canvas=document.createElement('canvas')
    canvas.width=canvas.height=224
    const ctx=canvas.getContext('2d')!
    ctx.imageSmoothingQuality='high'
    ctx.drawImage(img,0,0,224,224)
    const {data}=ctx.getImageData(0,0,224,224)
    const n=224*224, input=new Float32Array(n*3)
    for(let c=0;c<3;c++){
      const mean=[.485,.456,.406][c],sd=[.229,.224,.225][c]
      for(let i=0;i<n;i++)input[c*n+i]=(data[4*i+c]/255-mean)/sd
    }
    const output=await session.run({pixel_values:new ort.Tensor('float32',input,[1,3,224,224])})
    const scores=Array.from(output.scores.data as Float32Array)
    if(scores.length!==8||scores.some(x=>!Number.isFinite(x))||Math.abs(scores.reduce((a,b)=>a+b,0)-1)>.001)throw Error('Invalid result')
    return scores
  }
}
