#!/usr/bin/env python3
"""TAI-007: inspect original official Google YAMNet TFLite INT8 vs existing FP32 model.
No new model ID certification if only original FP32 YAMNet is verifiable.
"""
import hashlib,json,urllib.request,tempfile
from pathlib import Path
from tflite_runtime.interpreter import Interpreter
import numpy as np
URL="https://storage.googleapis.com/mediapipe-models/audio_classifier/yamnet/float32/latest/yamnet.tflite"
SHA="4d8b4a53282dc83ef04e3e7dbc4fbc98082e34e44ed798e16c3a0cdd4c584faf"
def main():
 with urllib.request.urlopen(urllib.request.Request(URL,headers={"User-Agent":"FastTrack54/1.0"}),timeout=90) as r:data=r.read(8000000)
 if hashlib.sha256(data).hexdigest()!=SHA:raise ValueError("publisher model changed")
 with tempfile.TemporaryDirectory() as work:
  file=Path(work)/"yamnet.tflite";file.write_bytes(data)
  interpreter=Interpreter(model_path=str(file));interpreter.allocate_tensors()
  inputs=interpreter.get_input_details();outputs=interpreter.get_output_details()
  dtypes=[str(x["dtype"]) for x in inputs+outputs]
 result={"model_id":"TAI-007","known_original_google_model_id":"TAI-034",
 "verified_file_sha256":SHA,"verified_bytes":len(data),"input_output_dtypes":dtypes,
 "verified_INT8_input_output":all(x["dtype"] in (np.int8,np.uint8) for x in inputs+outputs),
 "new_distinct_INT8_checkpoint_verified":False,"evidence_level_unchanged":"E0",
 "blocker":"Known official YAMNet is E3 TAI-034 with float32 interface; a distinct INT8 model must be sourced and tested."}
 out=Path("build/fasttrack54-007");out.mkdir(parents=True,exist_ok=True)
 (out/"report.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
 print(json.dumps(result,sort_keys=True))
if __name__=="__main__":main()
