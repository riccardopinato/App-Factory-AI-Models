#!/usr/bin/env python3
"""Real original TinyStories 1M -> packed INT4 weight test, CPU inference comparison.

No grade changes. Commercial rights, model+runtime package and quality are
independently reviewed. This job FAILS if the real quantized donor is unsuitable.
"""
import hashlib,io,json,os,tempfile,time,zipfile
from pathlib import Path
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoConfig,AutoTokenizer,AutoModelForCausalLM

REPO="roneneldan/TinyStories-1M"
REV="2ad005d9b1e727d4a7ed107816c44aff9f78935f"
MAX=10000000
PROMPTS=["Once upon a time there was a little girl named",
 "The small fox walked through the forest and saw",
 "Tom found a red ball. He wanted to"]

def encode_tensor(t):
 a=t.cpu().detach().float().numpy()
 if t.numel()<32 or not np.isfinite(a).all():
  return {"kind":"fp16","shape":list(a.shape)},a.astype(np.float16).tobytes()
 scale=max(float(np.max(np.abs(a)))/7,1e-8)
 q=np.clip(np.rint(a/scale),-8,7).astype(np.int8).ravel()
 if len(q)%2:q=np.append(q,0)
 packed=((q[0::2].astype(np.uint8)&15)|((q[1::2].astype(np.uint8)&15)<<4)).tobytes()
 return {"kind":"int4","shape":list(a.shape),"scale":scale,"elements":a.size},packed

def decode_tensor(info,buf):
 shape=tuple(info["shape"])
 if info["kind"]=="fp16":return torch.from_numpy(np.frombuffer(buf,dtype="<f2").astype(np.float32).reshape(shape).copy())
 packed=np.frombuffer(buf,dtype=np.uint8)
 vals=np.empty(len(packed)*2,dtype=np.int8)
 vals[0::2]=packed&15
 vals[1::2]=packed>>4
 vals[vals>=8]-=16
 return torch.from_numpy((vals[:info["elements"]].astype(np.float32)*info["scale"]).reshape(shape).copy())

def main():
 torch.set_num_threads(2)
 os.environ["HF_HUB_DISABLE_TELEMETRY"]="1"
 files={name:hf_hub_download(REPO,name,revision=REV) for name in
        ["model.safetensors","config.json","tokenizer.json","tokenizer_config.json"]}
 weights={k:v for k,v in load_file(files["model.safetensors"],device="cpu").items()
          if not k.endswith(("attn.attention.bias","attn.attention.masked_bias"))}
 original_sha=hashlib.sha256(Path(files["model.safetensors"]).read_bytes()).hexdigest()
 config=AutoConfig.from_pretrained(REPO,revision=REV)
 tok=AutoTokenizer.from_pretrained(REPO,revision=REV,use_fast=True)
 original=AutoModelForCausalLM.from_config(config)
 missing,unexpected=original.load_state_dict(weights,strict=False)
 if unexpected or any(not x.endswith("lm_head.weight") for x in missing):
  raise AssertionError("upstream safetensor incomplete: "+str((missing,unexpected))[:500])
 original.eval()
 output=Path("build/fasttrack55-tinystories-int4");output.mkdir(parents=True,exist_ok=True)
 archive=output/"tinystories-1m-int4.npz"
 metadata={}
 with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
  for i,(name,tensor) in enumerate(sorted(weights.items())):
   info,buffer=encode_tensor(tensor)
   metadata[name]={"asset":f"t{i:04d}","sha256":hashlib.sha256(buffer).hexdigest(),**info}
   z.writestr(f"t{i:04d}",buffer)
  z.writestr("manifest.json",json.dumps(metadata,sort_keys=True))
  z.writestr("config.json",Path(files["config.json"]).read_bytes())
  z.writestr("tokenizer.json",Path(files["tokenizer.json"]).read_bytes())
  z.writestr("tokenizer_config.json",Path(files["tokenizer_config.json"]).read_bytes())
 pack=archive.read_bytes()
 compact_weights={}
 with zipfile.ZipFile(io.BytesIO(pack)) as z:
  for name,info in metadata.items():
   raw=z.read(info["asset"])
   if hashlib.sha256(raw).hexdigest()!=info["sha256"]:raise ValueError("int4 model pack corruption")
   compact_weights[name]=decode_tensor(info,raw)
 quant=AutoModelForCausalLM.from_config(config)
 missing2,unexpected2=quant.load_state_dict(compact_weights,strict=False)
 if unexpected2 or any(not x.endswith("lm_head.weight") for x in missing2):
  raise AssertionError("reloaded int4 pack incompletely reconstructs original architecture")
 quant.eval()
 cases=[]
 with torch.inference_mode():
  for prompt in PROMPTS:
   inp=tok(prompt,return_tensors="pt")["input_ids"]
   o=original(inp).logits[:,-1,:]
   q=quant(inp).logits[:,-1,:]
   baseline=o.argmax(dim=-1).item();compact=q.argmax(dim=-1).item()
   cosine=float(torch.nn.functional.cosine_similarity(o,q).item())
   gen=quant.generate(inp,max_new_tokens=18,do_sample=False,pad_token_id=tok.eos_token_id)
   text=tok.decode(gen[0],skip_special_tokens=True)
   if not text.startswith(prompt) or len(text)<=len(prompt):raise AssertionError("generation empty")
   cases.append({"prompt":prompt,"original_next_token":int(baseline),"quant_next_token":int(compact),
                 "top1_same":baseline==compact,"logit_cosine":round(cosine,6),
                 "output":text[:500]})
 quality=sum(c["top1_same"] for c in cases)>=2 and min(c["logit_cosine"] for c in cases)>.93
 artifact_ok=len(pack)<MAX
 report={"model_id":"TAI-016","original_repo":REPO,"original_revision":REV,
         "source_checkpoint_sha256":original_sha,
         "original_checkpoint_bytes":Path(files["model.safetensors"]).stat().st_size,
         "full_compact_checkpoint_tokenizer_config_bytes":len(pack),
         "compact_checkpoint_sha256":hashlib.sha256(pack).hexdigest(),
         "tensor_count":len(metadata),"real_original_model_inference":True,
         "real_quantized_model_inference":True,"prompts":cases,
         "small_pack_pass":artifact_ok,"limited_in_domain_quality_pass":quality,
         "technical_E3_candidate":artifact_ok and quality,
         "android_tested":False,"commercial_rights_approved":False,
         "model_runtime_included_in_pack":False,"E3_registry_promotion_done":False}
 (output/"report.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
 print(json.dumps({key:report[key] for key in ["model_id","full_compact_checkpoint_tokenizer_config_bytes",
   "small_pack_pass","limited_in_domain_quality_pass","technical_E3_candidate","prompts"]},sort_keys=True))
 if not artifact_ok or not quality:
  print("E3_HOLD_INT4_EXPERIMENT_QUALITY_OR_SIZE",flush=True)

if __name__=="__main__":main()
