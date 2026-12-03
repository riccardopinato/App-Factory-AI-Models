#!/usr/bin/env python3
"""TAI-044 official TensorFlow DeeplabV3 checkpoint byte, tensor dtype and functional CPU probe."""
import hashlib,json,urllib.request,tempfile
from pathlib import Path
URL="https://storage.googleapis.com/download.tensorflow.org/models/tflite/task_library/image_segmentation/rpi/lite-model_deeplabv3_1_metadata_2.tflite"
SOURCE_COMMIT="7bb89121bc0375c048e8c186d0a0805595c67c3c"
LIMIT=10000000
def main():
 from tflite_runtime.interpreter import Interpreter
 import numpy as np
 with urllib.request.urlopen(urllib.request.Request(URL,headers={"User-Agent":"FastTrack53/1.0"}),timeout=90) as resp:
  data=resp.read(LIMIT+1)
 result={"model_id":"TAI-044","original_tf_examples_revision":SOURCE_COMMIT,
 "publisher_exact_URL":URL,"bytes_observed_at_least":len(data),"model_under_10mb":len(data)<=LIMIT,
 "int8_model_verified":False,"cpu_inference_verified":False,"evidence_level_unchanged":"E0",
 "blocker":"need exact model architecture and quantized input/output semantics, not generic segmentation family","android_tested":False}
 if len(data)<=LIMIT:
  result["sha256"]=hashlib.sha256(data).hexdigest()
  with tempfile.TemporaryDirectory() as work:
   path=Path(work)/"deeplab.tflite";path.write_bytes(data)
   runner=Interpreter(model_path=str(path),num_threads=1);runner.allocate_tensors()
   inputs=runner.get_input_details();outputs=runner.get_output_details()
   result["inputs"]=[{"shape":x["shape"].tolist(),"dtype":str(x["dtype"])} for x in inputs]
   result["outputs"]=[{"shape":x["shape"].tolist(),"dtype":str(x["dtype"])} for x in outputs]
   result["int8_model_verified"]=len(inputs)==1 and inputs[0]["dtype"] in (np.int8,np.uint8)
   if len(inputs)==1 and int(np.prod(inputs[0]["shape"]))<=3000000:
    x=inputs[0];arr=np.zeros(x["shape"],dtype=x["dtype"]);runner.set_tensor(x["index"],arr);runner.invoke()
    result["cpu_inference_verified"]=all(np.isfinite(runner.get_tensor(y["index"])).all() for y in outputs)
   result["blocker"]="original model may not be specified INT8 MobileNetV2 variant; functional zero-input is not labelled segmentation quality"
 path=Path("build/fasttrack53-044.json");path.parent.mkdir(exist_ok=True)
 path.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
 print(json.dumps(result,sort_keys=True))
if __name__=="__main__":main()
