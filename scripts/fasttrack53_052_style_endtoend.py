#!/usr/bin/env python3
"""Real original two-stage arbitrary style transfer on two SHA-pinned photographs.

This measures graph functionality and observable style differences, not artistic
quality, Android performance, licensing or production release.
"""
import hashlib,io,json,tempfile,urllib.request
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
from tflite_runtime.interpreter import Interpreter
BASE="https://storage.googleapis.com/download.tensorflow.org/models/tflite/task_library/style_transfer/ios/"
NAMES=("magenta_arbitrary-image-stylization-v1-256_int8_prediction_1.tflite",
"magenta_arbitrary-image-stylization-v1-256_int8_transfer_1.tflite")
SHAS=("af6ad4b2e7aeba0675f32636082ab915ced5375229a3f8aff7e714c6213f5ed2",
"7a1550643cf034a4d813c0aa276976cd15da4141b4f1ec3631db1d0d9c8e2cd1")
PHOTOS=(
 ("portrait","https://storage.googleapis.com/mediapipe-assets/portrait.jpg","a6f11efaa834706db23f275b6115058fa87fc7f14362681e6abe14e82749de3e"),
 ("person","https://images.pexels.com/photos/4384679/pexels-photo-4384679.jpeg","4dbdf2f342597a2415c96e82052217e083e61d72500c711b2cd0eebaeb8a58c6"))
def fetch(url,sha,limit):
 with urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"FastTrack53/1.0"}),timeout=90) as r:
  data=r.read(limit+1)
 if not data or len(data)>limit or hashlib.sha256(data).hexdigest()!=sha:raise ValueError("pinned asset changed")
 return data
def resize(raw,width,height):
 return (np.asarray(ImageOps.fit(Image.open(io.BytesIO(raw)).convert("RGB"),(width,height),
  method=Image.Resampling.LANCZOS),dtype=np.float32)/255.0)[None,:,:,:]
def one(runner,values):
 inp=runner.get_input_details();out=runner.get_output_details()
 if len(inp)!=len(values) or len(out)!=1:raise ValueError("unexpected full original two-stage interface")
 for x,arr in zip(inp,values):
  if tuple(x["shape"])!=arr.shape or x["dtype"]!=arr.dtype:raise ValueError("incorrect input tensor")
  runner.set_tensor(x["index"],arr)
 runner.invoke()
 result=runner.get_tensor(out[0]["index"])
 if not np.isfinite(result).all():raise ValueError("nonfinite style transfer output")
 return result
def main():
 photos={label:fetch(url,sha,1200000) for label,url,sha in PHOTOS}
 with tempfile.TemporaryDirectory() as work:
  runners=[]
  for i,name in enumerate(NAMES):
   payload=fetch(BASE+name,SHAS[i],9000000)
   path=Path(work)/name;path.write_bytes(payload)
   runner=Interpreter(model_path=str(path),num_threads=2);runner.allocate_tensors()
   runners.append(runner)
  pred,trans=runners
  p=pred.get_input_details()[0]["shape"];t=trans.get_input_details()[0]["shape"]
  if tuple(p)!=(1,256,256,3) or tuple(t)!=(1,384,384,3):raise ValueError("source graph changed")
  embeddings={}
  for label,raw in photos.items():
   embeddings[label]=one(pred,[resize(raw,256,256)])
  rendered={}
  records=[]
  for content in ("portrait","person"):
   input_img=resize(photos[content],384,384)
   for style in ("portrait","person"):
    output=one(trans,[input_img,embeddings[style]])
    if tuple(output.shape)!=(1,384,384,3):raise ValueError("invalid style output shape")
    std=float(np.std(output));changed=float(np.mean(np.abs(output-input_img)))
    if std<.015 or changed<.005:raise ValueError("original model output collapsed or did not transform")
    rendered[(content,style)]=output.copy()
    records.append({"content":content,"style":style,"output_std":round(std,6),
     "mean_abs_delta_from_content":round(changed,6),
     "output_sha256":hashlib.sha256(output.astype("<f4").tobytes()).hexdigest()})
 differences={}
 for content in ("portrait","person"):
  d=float(np.mean(np.abs(rendered[(content,"portrait")]-rendered[(content,"person")])))
  if d<.001:raise ValueError("different source styles yield same output")
  differences[content]=round(d,6)
 # Quantized kernels, despite FP32 input/output, are not an INT8 interface.
 internal=[]
 for runner in runners:
  details=runner.get_tensor_details()
  internal.append({"int8_tensors":sum(x["dtype"] in (np.int8,np.uint8) for x in details),
                   "float32_tensors":sum(x["dtype"]==np.float32 for x in details)})
 report={"model_id":"TAI-052","source_revision":"7bb89121bc0375c048e8c186d0a0805595c67c3c",
         "source_model_sha256":list(SHAS),
         "source_photos_sha256":{label:sha for label,_,sha in PHOTOS},
         "complete_2stage_original_cpu_graph_tested":True,
         "full_checkpoint_bytes":3113236,"image_conditions":records,
         "same_content_style_variation_mae":differences,"internal_dtype_statistics":internal,
         "evidence_level_unchanged":"E0","candidate_certification_scope":"Linux CPU: 2 Google/Pexels real photos x 2 distinct styles with original publisher Magenta 2-stage pretrained models",
         "semantic_style_quality_tested":False,"android_tested":False,
         "commercial_redistribution_approved":False}
 out=Path("build/fasttrack53-052-endtoend.json");out.parent.mkdir(exist_ok=True)
 out.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
 print(json.dumps({"model":"TAI-052","conditions":len(records),"style_variations":differences,
                   "internal":internal,"stage_promotion":False},sort_keys=True))
if __name__=="__main__":main()
