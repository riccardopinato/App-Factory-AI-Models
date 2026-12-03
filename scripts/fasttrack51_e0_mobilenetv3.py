#!/usr/bin/env python3
"""TAI-003 publisher model source discovery and real CPU TFLite images (E0).

Discovery run resolves an upstream Hugging Face immutable commit and measured
model SHA-256; a later revision MUST pin both before any E3 claim.
"""
import hashlib,io,json,tempfile
from pathlib import Path
from scripts.fasttrack50_real_campaigns import fetch,PERSON_URL,PERSON_SHA,PORTRAIT_URL,PORTRAIT_SHA

REPO="litert-community/MobileNet-v3-small"
FILE="mobilenet_v3_small_int8_channelwise.tflite"
LIMIT=10_000_000

def run():
 from huggingface_hub import HfApi,hf_hub_download
 import numpy as np
 from PIL import Image
 from tflite_runtime.interpreter import Interpreter
 info=HfApi().model_info(REPO,files_metadata=True)
 revision=info.sha
 if len(revision)!=40:raise ValueError("unverifiable model revision")
 asset=next((x for x in info.siblings if x.rfilename==FILE),None)
 if asset is None:
  catalog=HfApi().list_repo_files(REPO,revision=revision)
  if FILE not in catalog:
   report={"model_id":"TAI-003","experiment":"FASTTRACK51_PUBLISHER_INT8_WITHDRAWAL",
    "publisher_repository":REPO,"observed_repository_sha":revision,
    "withdrawn_file":FILE,"file_present_at_exact_source_revision":False,
    "currently_published_files":catalog,
    "publisher_removal_commit":"16a1a16018be8bf3db791b816387563f2204d756",
    "publisher_reason":"Original static INT8 checkpoint withdrawn after severe classification accuracy degradation",
    "source_evidence_url":"https://huggingface.co/litert-community/MobileNet-v3-small/commit/16a1a16018be8bf3db791b816387563f2204d756",
    "result":"E0_HOLD_PUBLISHER_WITHDRAWN_UNRELIABLE_INT8",
    "original_model_tested":False,"android_tested":False,"stage_promotion_applied":False}
   output=Path("build/fasttrack51-mobilenetv3.json")
   output.parent.mkdir(parents=True,exist_ok=True)
   output.write_text(json.dumps(report,indent=2,sort_keys=True)+"\\n")
   print(json.dumps({"model":"TAI-003","publisher_revision":revision,
    "result":report["result"],"promotion":False},sort_keys=True),flush=True)
   return
  from types import SimpleNamespace
  asset=SimpleNamespace(size=None,lfs=None)
 if asset.size is not None and asset.size>=LIMIT:raise ValueError("model exceeds limit")
 with tempfile.TemporaryDirectory() as work:
  path=Path(hf_hub_download(REPO,FILE,revision=revision,local_dir=work))
  data=path.read_bytes()
  if not 0<len(data)<LIMIT:raise ValueError("original binary exceeds 10MB")
  digest=hashlib.sha256(data).hexdigest()
  lfs=getattr(asset,"lfs",None) or {}
  publisher_sha=lfs.get("sha256") if isinstance(lfs,dict) else getattr(lfs,"sha256",None)
  if publisher_sha and publisher_sha!=digest:
   raise ValueError("publisher model LFS hash mismatch")
  runtime=Interpreter(model_path=str(path),num_threads=1)
  runtime.allocate_tensors()
  inputs=runtime.get_input_details();outputs=runtime.get_output_details()
  if len(inputs)!=1 or len(outputs)!=1:raise ValueError("unexpected TFLite schema")
  inp=inputs[0];out=outputs[0]
  shape=list(inp["shape"])
  if len(shape)!=4 or shape[0]!=1 or shape[-1]!=3 or shape[1]>512 or shape[2]>512:
   raise ValueError("unexpected image input")
  results=[]
  for label,url,sha in (("person",PERSON_URL,PERSON_SHA),("portrait",PORTRAIT_URL,PORTRAIT_SHA)):
   raw=fetch(url,5_000_000)
   if hashlib.sha256(raw).hexdigest()!=sha:raise ValueError("image source drift")
   rgb=np.asarray(Image.open(io.BytesIO(raw)).convert("RGB").resize((shape[2],shape[1])),dtype=np.float32)
   results.append(infer(runtime,inp,out,label,rgb,sha))
  blank=np.full((shape[1],shape[2],3),255,dtype=np.float32)
  results.append(infer(runtime,inp,out,"white",blank,hashlib.sha256(blank.tobytes()).hexdigest()))
 result={"model_id":"TAI-003","experiment":"FASTTRACK51_ORIGINAL_INT8_MOBILENETV3_SOURCE_DISCOVERY",
         "repo":REPO,"revision_observed":revision,"checkpoint":FILE,
         "checkpoint_bytes":len(data),"checkpoint_sha256":digest,
         "model_lfs_publisher_sha256":publisher_sha,
         "input_shape":shape,"input_dtype":str(inp["dtype"]),"output_shape":list(out["shape"]),
         "inference_cases":results,
         "source_pinned_in_script":False,"semantic_ground_truth_checked":False,
         "runtime_pack_complete_verified":False,"evidence_level_unchanged":"E0",
         "device_tested":False,"commercial_release_approved":False}
 output=Path("build/fasttrack51-mobilenetv3.json")
 output.parent.mkdir(parents=True,exist_ok=True)
 output.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
 print(json.dumps({"model":"TAI-003","revision":revision,"bytes":len(data),
                   "sha256":digest,"results":results,"promotion":False},sort_keys=True),flush=True)

def infer(runtime,inp,out,label,rgb,sha):
 import numpy as np
 if inp["dtype"]==np.float32:
  tensor=(rgb/127.5-1.0).astype(np.float32)[None,:,:,:]
 elif inp["dtype"] in (np.int8,np.uint8):
  scale,zp=inp["quantization"]
  if scale<=0:raise ValueError("missing quantized input metadata")
  # ImageNet model variants typically expect [0,1] or [-1,1].
  # This is strictly a discovery probe; normalization must be source-verified.
  tensor=np.clip(np.round((rgb/255.0)/scale+zp),
   np.iinfo(inp["dtype"]).min,np.iinfo(inp["dtype"]).max).astype(inp["dtype"])[None,:,:,:]
 else:raise ValueError("unsupported original input dtype")
 runtime.set_tensor(inp["index"],tensor);runtime.invoke()
 values=runtime.get_tensor(out["index"]).astype(np.float32).reshape(-1)
 scale,zp=out["quantization"]
 if scale>0:values=(values-zp)*scale
 if len(values)<10 or not np.isfinite(values).all():raise ValueError("invalid original output")
 top=sorted(range(len(values)),key=lambda i:-float(values[i]))[:5]
 return {"label":label,"source_sha256":sha,"top5_indices":top,
         "top5_scores":[round(float(values[i]),6) for i in top],"class_count":len(values)}

if __name__=="__main__":run()
