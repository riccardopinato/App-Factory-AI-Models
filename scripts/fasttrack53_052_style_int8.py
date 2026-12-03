#!/usr/bin/env python3
"""TAI-052 measure BOTH official INT8 style prediction/transform models; functional tensor probes."""
import hashlib,json,urllib.request,tempfile
from pathlib import Path
BASE="https://storage.googleapis.com/download.tensorflow.org/models/tflite/task_library/style_transfer/ios/"
NAMES=["magenta_arbitrary-image-stylization-v1-256_int8_prediction_1.tflite",
       "magenta_arbitrary-image-stylization-v1-256_int8_transfer_1.tflite"]
SOURCE_COMMIT="7bb89121bc0375c048e8c186d0a0805595c67c3c"
def main():
 import numpy as np
 from tflite_runtime.interpreter import Interpreter
 models=[];total=0
 for name in NAMES:
  url=BASE+name
  with urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"FastTrack53/1.0"}),timeout=90) as resp:
   data=resp.read(10000001)
  total+=len(data);item={"name":name,"transport_bytes_observed":len(data)}
  if len(data)<=10000000:
   item["sha256"]=hashlib.sha256(data).hexdigest()
   with tempfile.TemporaryDirectory() as work:
    path=Path(work)/"source.tflite";path.write_bytes(data)
    runner=Interpreter(model_path=str(path),num_threads=1);runner.allocate_tensors()
    inp=runner.get_input_details();out=runner.get_output_details()
    item["inputs"]=[{"shape":x["shape"].tolist(),"dtype":str(x["dtype"])} for x in inp]
    item["outputs"]=[{"shape":x["shape"].tolist(),"dtype":str(x["dtype"])} for x in out]
    item["int8_interface"]=all(x["dtype"] in (np.int8,np.uint8) for x in inp+out)
    if sum(int(np.prod(x["shape"])) for x in inp)<=3000000:
     for x in inp:runner.set_tensor(x["index"],np.zeros(x["shape"],dtype=x["dtype"]))
     runner.invoke()
     item["cpu_graph_invoked"]=all(np.isfinite(runner.get_tensor(x["index"])).all() for x in out)
  models.append(item)
 result={"model_id":"TAI-052","original_tf_examples_revision":SOURCE_COMMIT,
 "original_publisher_two_stage_models":models,"measured_total_lower_bound_bytes":total,
 "two_stage_complete_pack_under_10mb":total<10000000 and all("sha256" in x for x in models),
 "real_style_quality_tested":False,"evidence_level_unchanged":"E0",
 "blocker":"two-stage combined pack must fit under 10MB and real source+style semantic output evaluated; zero-input tensor probe is not quality",
 "android_tested":False}
 path=Path("build/fasttrack53-052.json");path.parent.mkdir(exist_ok=True)
 path.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
 print(json.dumps(result,sort_keys=True))
if __name__=="__main__":main()
