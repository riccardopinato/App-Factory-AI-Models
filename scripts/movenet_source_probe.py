#!/usr/bin/env python3
"""Source DISCOVERY only: official TF Hub MoveNet Lightning INT8 TFLite.
This does not certify keypoint accuracy or license distribution.
"""
import hashlib
import json
import urllib.request
from urllib.parse import urlparse

URL = "https://tfhub.dev/google/lite-model/movenet/singlepose/lightning/tflite/int8/4?lite-format=tflite"
EXPECTED_SHA = "cd7cc22fa946e5d146a7b98d496853e1923e22828d3972d579973f27f91bb105"
EXPECTED_BYTES = 2_894_840

def run():
    import numpy as np
    import tflite_runtime.interpreter as tflite

    req=urllib.request.Request(URL, headers={"User-Agent":"AppFactoryTinyAI-Wave2/1.0"})
    with urllib.request.urlopen(req,timeout=80) as f:
        final=f.geturl()
        host=urlparse(final).hostname
        if urlparse(final).scheme != "https" or host not in {"tfhub.dev","storage.googleapis.com","www.kaggle.com","kaggle.com"}:
            raise ValueError(f"unverified model download origin: {host}")
        data=f.read(9_999_999+1)
    if len(data)>=10_000_000 or data[4:8]!=b"TFL3":
        raise ValueError(f"not a <10MB TFLite checkpoint, response bytes={len(data)}")
    digest=hashlib.sha256(data).hexdigest()
    if digest != EXPECTED_SHA or len(data) != EXPECTED_BYTES:
        raise ValueError("official checkpoint changed from pinned version")
    interpreter=tflite.Interpreter(model_content=data,num_threads=2)
    interpreter.allocate_tensors()
    inputs=interpreter.get_input_details()
    outputs=interpreter.get_output_details()
    if len(inputs)!=1 or len(outputs)!=1:
        raise AssertionError("unexpected MoveNet graph")
    t=inputs[0]
    blank=np.zeros(t["shape"],dtype=t["dtype"])
    interpreter.set_tensor(t["index"],blank)
    interpreter.invoke()
    result=interpreter.get_tensor(outputs[0]["index"])
    if not np.isfinite(result).all() or result.size<17*3:
        raise ValueError("invalid pose tensor")
    print(json.dumps({"model_id":"TAI-047","upstream":URL,
       "final_download_host":host,"model_bytes":len(data),"model_sha256":digest,
       "input_dtype":str(t["dtype"]),"input_shape":t["shape"].tolist(),
       "output_shape":list(result.shape),"output_dtype":str(result.dtype),
       "result_min":float(np.min(result)),"result_max":float(np.max(result)),
       "scope":"blank zero-tensor graph invocation only, not person/pose accuracy",
       "e3_certified":False,"android_tested":False,"rights_cleared":False},sort_keys=True),flush=True)
    print("MOVENET_SOURCE_DISCOVERY_AND_GRAPH_SMOKE_PASS_NOT_E3",flush=True)

if __name__=="__main__":
    run()
