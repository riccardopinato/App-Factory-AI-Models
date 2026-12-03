#!/usr/bin/env python3
"""RNNoise publisher-pinned archive discovery, not denoising inference.
Source revision is pinned to official Xiph Git SHA and model_version SHA256.
"""
import hashlib
import io
import json
import tarfile
import urllib.request

SOURCE_COMMIT="70f1d256acd4b34a572f999a05c87bf00b67730d"
MODEL_ARCHIVE_SHA="0a8755f8e2d834eff6a54714ecc7d75f9932e845df35f8b59bc52a7cfe6e8b37"
MODEL_URL=f"https://media.xiph.org/rnnoise/models/rnnoise_data-{MODEL_ARCHIVE_SHA}.tar.gz"

def run():
    request=urllib.request.Request(MODEL_URL,headers={"User-Agent":"AppFactoryTinyAI-Wave2/1.0"})
    with urllib.request.urlopen(request,timeout=80) as f:
        if f.geturl()!=MODEL_URL:
            raise ValueError("unexpected archive redirect")
        payload=f.read(10_000_000+1)
    if len(payload)>10_000_000:
        print(json.dumps({"model_id":"TAI-038","source_commit":SOURCE_COMMIT,
           "official_archive_url":MODEL_URL,"transport_bytes_exceed":10_000_000,
           "status":"HOLD_TRANSPORT_ABOVE_DISCOVERY_CAP",
           "note":"Not an estimate of actual executable weights; separate compact model pack not verified",
           "inference_tested":False,"eligible_pack_verified":False},sort_keys=True),flush=True)
        return
    digest=hashlib.sha256(payload).hexdigest()
    print(json.dumps({"archive_http_bytes":len(payload),"observed_sha256":digest,"expected_sha256":MODEL_ARCHIVE_SHA,"magic_hex":payload[:8].hex()}),flush=True)
    if digest!=MODEL_ARCHIVE_SHA:
        raise ValueError("publisher model_version SHA-256 mismatch: reject untrusted archive")
    with tarfile.open(fileobj=io.BytesIO(payload),mode="r:gz") as archive:
        members=[m for m in archive.getmembers() if m.isfile()]
        if any(m.size > 25_000_000 or m.name.startswith("/") or ".." in m.name.split("/") for m in members):
            raise ValueError("unapproved archive paths or sizes")
        assets=[]
        for m in members:
            f=archive.extractfile(m)
            if f is None: raise ValueError("archive member missing")
            data=f.read()
            assets.append({"name":m.name,"bytes":len(data),"sha256":hashlib.sha256(data).hexdigest()})
    print(json.dumps({"model_id":"TAI-038","source_commit":SOURCE_COMMIT,
          "source_url":MODEL_URL,"archive_bytes":len(payload),"archive_sha256":digest,
          "assets":assets,"scope":"official weights source archive authenticated, no denoising inference",
          "e3_certified":False,"android_tested":False,"commercial_rights_approved":False},sort_keys=True),flush=True)
    print("RNNOISE_SOURCE_ARCHIVE_SHA256_PIN_PASS_NO_INFERENCE",flush=True)

if __name__=="__main__":
    run()
