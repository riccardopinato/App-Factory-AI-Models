#!/usr/bin/env python3
"""Actual PP-OCRv4 English CTC decode from pinned original model + dictionary."""
import json
import tempfile
import hashlib
from scripts.validate_registry import ROOT
from scripts.paddle_ocr_cpu_infer import read_verified_model,guarded_extract
CASES=("HELLO 123","NOTES","WORLD DAYS","123456")

def ctc_greedy(scores, characters):
    import numpy as np
    if scores.ndim!=3 or scores.shape[0]!=1:
        raise ValueError("unexpected Paddle recognizer output shape")
    vocab=list(characters)
    if scores.shape[-1]==len(vocab)+2:
        vocab.append(" ")
    if scores.shape[-1]!=len(vocab)+1:
        raise ValueError("CTC character classes do not match dictionary")
    argmax=np.argmax(scores[0],axis=-1).tolist()
    result=[]
    prev=None
    for v in argmax:
        if v!=0 and v!=prev:
            result.append(vocab[v-1])
        prev=v
    return "".join(result)

def normalize(text):
    return "".join(c for c in text.casefold() if c.isalnum())

def prepare(text,variant):
    import numpy as np
    from PIL import Image,ImageDraw,ImageFont
    img=Image.new("RGB",(320,48),"white")
    if variant=="default":
        font=ImageFont.load_default(size=18)
    else:
        font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",24 if variant=="medium" else 28)
    ImageDraw.Draw(img).text((10,6),text,fill="black",font=font)
    pixels=np.asarray(img,dtype=np.float32)[:,:,::-1]
    return np.ascontiguousarray(((pixels/255.0-0.5)/0.5).transpose(2,0,1)[None,:,:,:],dtype=np.float32)

def main():
    import paddle
    import numpy as np
    tar,members,dictionary=read_verified_model("TAI-037")
    entry=next(m for m in json.loads((ROOT/"registry/MODELS.json").read_text())["models"] if m["id"]=="TAI-037")
    digest=hashlib.sha256()
    for item in entry["source_assets"]:
        digest.update(item["path"].encode("utf-8")+b"\x00"+str(item["bytes"]).encode("ascii")+b"\x00"+bytes.fromhex(item["sha256"]))
    if digest.hexdigest()!=entry["pack_sha256"] or sum(x["bytes"] for x in entry["source_assets"])!=entry["pack_verified_bytes"]:
        raise ValueError("the complete source model plus dictionary checksum differs from approved pack")
    if dictionary is None:
        raise ValueError("expected exact source-pinned English dictionary")
    characters=dictionary.decode("utf-8").splitlines()
    with tempfile.TemporaryDirectory(prefix="tinyai-ocr-ctc-") as root:
        model,params=guarded_extract(tar,members,root)
        cfg=paddle.inference.Config(str(model),str(params))
        cfg.disable_gpu()
        cfg.enable_new_ir(True)
        cfg.switch_ir_optim(False)
        cfg.disable_glog_info()
        cfg.set_cpu_math_library_num_threads(1)
        predictor=paddle.inference.create_predictor(cfg)
        if len(predictor.get_input_names())!=1 or len(predictor.get_output_names())!=1:
            raise ValueError("unexpected OCR recognizer tensor inputs")
        inp=predictor.get_input_handle(predictor.get_input_names()[0])
        out=predictor.get_output_handle(predictor.get_output_names()[0])
        results=[]
        for variant in ("default","medium","large"):
            for text in CASES:
                array=prepare(text,variant)
                inp.reshape(array.shape)
                inp.copy_from_cpu(array)
                predictor.run()
                raw=np.asarray(out.copy_to_cpu())
                if not raw.size or not np.isfinite(raw).all():
                    raise ValueError("invalid CTC output")
                decoded=ctc_greedy(raw,characters)
                results.append({"expected":text,"decoded":decoded,"font":variant,
                                "matches":normalize(text)==normalize(decoded),
                                "output_shape":list(raw.shape)})
    matched=sum(r["matches"] for r in results)
    if matched!=len(results) or len(results)!=12:
        print("CTC_RECOGNITION_REGRESSION "+json.dumps(results,sort_keys=True),flush=True)
        raise ValueError(f"strict 12-case text regression failed: {matched}/{len(results)}")
    print("PADDLE_REAL_CTC_DECODE "+json.dumps({
       "result":"PINNED_CTC_12_CASE_TEXT_REGRESSION_PASS",
       "model_id":"TAI-037","total_generated_images":len(results),
       "matching_generated_images":matched,"samples":results,
       "real_photo_accuracy_tested":False,"android_tested":False,
       "model_rights_cleared":False,"evidence_stage":"E2_UNTIL_EXACT_TEXT_ASSERTED_AND_PINNED"
    },sort_keys=True),flush=True)

if __name__=="__main__":
    main()
