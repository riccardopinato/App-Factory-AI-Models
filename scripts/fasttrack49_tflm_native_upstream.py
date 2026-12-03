#!/usr/bin/env python3
"""Run original, immutable TensorFlow Lite Micro native C++ example tests.

These tests operate on original upstream embedded model and checked-in fixtures.
They are NOT equivalent to executing our standalone .tflite through Python.
Fail if the pinned repository HEAD or native test output differs.
"""
import argparse
import hashlib
import json
import pathlib
import re
import subprocess
import tempfile

from scripts.validate_registry import ROOT

UPSTREAM = "https://github.com/tensorflow/tflite-micro.git"
COMMIT = "4952ab5ce4a291ec56a8e427b45756590601d4d0"
TARGETS = {
    "TAI-013": "test_micro_speech_test",
    "TAI-033": "test_person_detection_test",
}


def run(args,cwd=None,timeout=900):
    p=subprocess.run(args,cwd=cwd,check=False,timeout=timeout,text=True,
                          stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    if p.returncode!=0:
        print("UPSTREAM_NATIVE_COMMAND_FAIL "+json.dumps({"cmd":args,"exit":p.returncode,"tail":p.stdout[-7000:] if p.stdout else ""}),flush=True)
        raise subprocess.CalledProcessError(p.returncode,args)
    return p.stdout


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--model-id",required=True,choices=sorted(TARGETS))
    opt=parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="fasttrack49-native-") as work:
        root=pathlib.Path(work)/"tflm"
        run(["git","clone","--filter=blob:none","--no-checkout",UPSTREAM,str(root)],timeout=240)
        run(["git","checkout","--detach",COMMIT],cwd=root,timeout=240)
        head=run(["git","rev-parse","HEAD"],cwd=root).strip()
        if head!=COMMIT: raise AssertionError("upstream revision was not pinned")
        # Makefile target documented in exact TensorFlow Micro Speech / Person Detection source.
        result=run(["make","-f","tensorflow/lite/micro/tools/make/Makefile",
                    TARGETS[opt.model_id]],cwd=root,timeout=1500)
        if "~~~ALL TESTS PASSED~~~" not in result:
            raise AssertionError("upstream native fixture test does not report PASS: "+result[-4000:])
        if "Invoke failed" in result or "FAILED" in result:
            raise AssertionError("upstream interpreter native test reports failure")
        entry=next(m for m in json.loads((ROOT/"registry/MODELS.json").read_text())["models"]
                   if m["id"]==opt.model_id)
        authenticated=[]
        for asset in entry["source_assets"]:
            source=root/asset["path"]
            data=source.read_bytes()
            digest=hashlib.sha256(data).hexdigest()
            if len(data)!=asset["bytes"] or digest!=asset["sha256"]:
                raise AssertionError("registry pack does not match pinned upstream input binary")
            stem=source.stem
            cc_candidates=list((root/"gen").rglob(stem+"_model_data.cc"))
            if len(cc_candidates)!=1:
                raise AssertionError(f"generated compiled model array not uniquely identified for {stem}: {len(cc_candidates)}")
            compiled_cc=cc_candidates[0].read_text(encoding="utf-8")
            raw_hex=re.findall(r"0x[0-9a-fA-F]+",compiled_cc)
            rebuilt=bytes(int(v,16) for v in raw_hex)
            if rebuilt!=data:
                raise AssertionError("compiled C++ model is not byte-identical to registry model")
            authenticated.append({"path":asset["path"],"bytes":len(data),
                                  "sha256":digest,"generated_cc":str(cc_candidates[0].relative_to(root)),
                                  "compiled_input_exact_sha256_verified":True})
        info={"model_id":opt.model_id,"source_commit":head,
              "native_test_target":TARGETS[opt.model_id],
              "fixture_scope":"original upstream TFLM C++ MicroInterpreter and source-built fixture inputs",
              "native_upstream_test_pass":True,
              "compiled_C_array_identical_to_registry_binaries":True,
              "all_source_assets":authenticated,
              "app_android_tested":False,"rights_cleared":False}
        print(json.dumps(info,sort_keys=True),flush=True)
        print("FASTTRACK49_UPSTREAM_NATIVE_TFLM_TEST_PASS_NOT_E4",flush=True)


if __name__=="__main__":
    main()
