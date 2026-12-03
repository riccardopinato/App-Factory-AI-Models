#!/usr/bin/env python3
"""Inspect 16KiB page compatibility for the actual prebuilt Android TFLite AAR."""
import argparse
import hashlib
import io
import json
import re
import struct
import urllib.request
import zipfile
import time
import urllib.error
MAVEN_URL="https://dl.google.com/dl/android/maven2/com/google/ai/edge/litert/litert/1.0.1/litert-1.0.1.aar"
REQUESTED_GRADLE_COORD="org.tensorflow:tensorflow-lite:2.17.0"
ACTUAL_RELOCATED_COORD="com.google.ai.edge.litert:litert:1.0.1"
MAX_AAR_BYTES=30_000_000
MAVEN_MIRROR_URL="https://maven.google.com/com/google/ai/edge/litert/litert/1.0.1/litert-1.0.1.aar"
REQUIRED_ALIGNMENT=16_384

def inspect_arm64_elf(data):
    if data[:4]!=b"\x7fELF" or len(data)<64:
        raise ValueError("not a valid ELF file")
    if data[4]!=2 or data[5]!=1:
        raise ValueError("expected little-endian 64-bit AArch64 ELF")
    machine=struct.unpack_from("<H",data,18)[0]
    if machine!=183:
        raise ValueError(f"expected AArch64 machine 183, got {machine}")
    phoff=struct.unpack_from("<Q",data,32)[0]
    entsize=struct.unpack_from("<H",data,54)[0]
    num=struct.unpack_from("<H",data,56)[0]
    if entsize<56 or num<1 or num>512 or phoff+entsize*num>len(data):
        raise ValueError("invalid ELF program header table")
    segments=[]
    for i in range(num):
        at=phoff+i*entsize
        if struct.unpack_from("<I",data,at)[0]!=1:
            continue
        p_offset=struct.unpack_from("<Q",data,at+8)[0]
        p_vaddr=struct.unpack_from("<Q",data,at+16)[0]
        p_align=struct.unpack_from("<Q",data,at+48)[0]
        if p_align<1:
            raise ValueError("invalid ELF LOAD alignment")
        segments.append({"offset":p_offset,"vaddr":p_vaddr,"align_bytes":p_align,
            "16k_eligible":p_align>=REQUIRED_ALIGNMENT and p_offset%REQUIRED_ALIGNMENT==p_vaddr%REQUIRED_ALIGNMENT})
    if not segments:
        raise ValueError("missing PT_LOAD")
    return segments

def fetch(expected_sha256=None):
    if expected_sha256 and not re.fullmatch(r"[a-f0-9]{64}",expected_sha256):
        raise ValueError("invalid expected sha256")
    data=None
    errors=[]
    for url in (MAVEN_MIRROR_URL,MAVEN_URL):
        for attempt in range(3):
            try:
                request=urllib.request.Request(url,headers={
                    "User-Agent":"AppFactoryTinyAI-ELF-Audit/1.0",
                    "Accept":"application/octet-stream"})
                with urllib.request.urlopen(request,timeout=50) as resp:
                    if resp.geturl() not in (url,MAVEN_URL):
                        raise ValueError("Google Maven URL redirected outside exact allowlist")
                    data=resp.read(MAX_AAR_BYTES+1)
                break
            except (urllib.error.HTTPError,urllib.error.URLError) as exc:
                errors.append(f"{url}: {type(exc).__name__} {getattr(exc,'code',str(exc))}")
                if attempt<2:
                    time.sleep(2*(attempt+1))
        if data is not None:
            break
    if data is None:
        raise RuntimeError("Official Google Maven relocation AAR unavailable: "+str(errors))
    if not data or len(data)>MAX_AAR_BYTES:
        raise ValueError("empty or oversized Maven AAR")
    digest=hashlib.sha256(data).hexdigest()
    if expected_sha256 and digest!=expected_sha256:
        raise ValueError("pinned Maven AAR checksum mismatch")
    return data,digest

def analyze_aar(data):
    if not zipfile.is_zipfile(io.BytesIO(data)):
        raise ValueError("not an AAR ZIP")
    evidence=[]
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for info in archive.infolist():
            if info.filename.startswith("jni/arm64-v8a/") and info.filename.endswith(".so"):
                if info.file_size>MAX_AAR_BYTES:
                    raise ValueError("oversized JNI library")
                blob=archive.read(info)
                segments=inspect_arm64_elf(blob)
                evidence.append({"file":info.filename,"bytes":len(blob),
                  "sha256":hashlib.sha256(blob).hexdigest(),"load_segments":segments,
                  "elf_16k_load_aligned":all(s["16k_eligible"] for s in segments)})
    if not evidence:
        raise ValueError("missing arm64-v8a JNI library")
    return evidence

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--expected-sha256")
    p.add_argument("--observe-unpinned",action="store_true")
    args=p.parse_args()
    if not args.expected_sha256 and not args.observe_unpinned:
        p.error("pin source SHA256 or explicitly discover once")
    data,digest=fetch(args.expected_sha256)
    evidence=analyze_aar(data)
    valid=all(lib["elf_16k_load_aligned"] for lib in evidence)
    print("TINYAI_NATIVE_16K_AUDIT "+json.dumps({
       "result":"ELF_PT_LOAD_16K_ALIGNED" if valid else "HOLD_ELF_PT_LOAD_16K_UNALIGNED",
       "source_aar_sha256":digest,"source_aar_bytes":len(data),"source_url":MAVEN_URL,
       "original_gradle_dependency":REQUESTED_GRADLE_COORD,"actual_relocated_dependency":ACTUAL_RELOCATED_COORD,
       "native_libraries":evidence,"all_arm64_elf_16k_aligned":valid,
       "apk_zipalign_16k_tested":False,"physical_android_16k_tested":False,
       "android_inference_tested":False,"model_rights_cleared":False,
       "scope":"Real Maven AAR ELF LOAD headers only; APK ZIP and physical runtime not tested"
    },sort_keys=True),flush=True)

if __name__=="__main__":
    main()
