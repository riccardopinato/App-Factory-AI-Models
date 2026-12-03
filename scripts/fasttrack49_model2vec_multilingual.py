#!/usr/bin/env python3
"""Source-locked model2vec: English and Italian semantic contrasts, every loss logged."""
import hashlib
import json
import tempfile
from pathlib import Path

from scripts.model2vec_probe import REQUIRED, SOURCE_REPO, SOURCE_REVISION

EXPECTED="117a39060380268a7d75713f6ba07b0c4a3b423359c26a5902d89de873ca25de"
FIXTURES=[
 ("en_cat", "A cat is asleep on a couch", "The kitten is napping on a sofa", "A train arrives at the station"),
 ("en_coffee", "I am drinking coffee", "I enjoy a warm cup of coffee", "The car needs new tires"),
 ("en_trip", "We traveled to the mountains", "Our journey took us into the hills", "The washing machine is running"),
 ("it_diario", "Oggi ho scritto una nota nel diario", "Ho annotato i miei pensieri nel quaderno", "Il treno è partito in orario"),
 ("it_cucina", "Preparo la cena con le verdure", "Sto cucinando un pasto a base di ortaggi", "Il gatto dorme sul divano"),
 ("it_auto", "Devo cambiare le gomme dell'auto", "È ora di sostituire gli pneumatici della macchina", "Leggo un libro sulla storia antica"),
]


def main():
    import numpy as np
    from huggingface_hub import snapshot_download
    from model2vec import StaticModel
    with tempfile.TemporaryDirectory() as work:
        destination=Path(work)
        snapshot_download(repo_id=SOURCE_REPO,revision=SOURCE_REVISION,
                          allow_patterns=list(REQUIRED),local_dir=str(destination))
        digest=hashlib.sha256()
        total=0
        for path in REQUIRED:
            data=(destination/path).read_bytes()
            total+=len(data)
            digest.update(path.encode()+b"\x00"+str(len(data)).encode()+b"\x00"+bytes.fromhex(hashlib.sha256(data).hexdigest()))
        if digest.hexdigest()!=EXPECTED or total>=10000000:
            raise ValueError("pinned full model pack mismatch or exceeds 10MB")
        model=StaticModel.from_pretrained(str(destination))
        texts=[phrase for _,*triple in FIXTURES for phrase in triple]
        vectors=np.asarray(model.encode(texts),dtype=np.float32)
    if vectors.shape[0]!=len(texts) or not np.isfinite(vectors).all():
        raise ValueError("invalid embedding output")
    norm=vectors/np.maximum(np.linalg.norm(vectors,axis=1,keepdims=True),1e-8)
    rows=[]
    for i,(tag,anchor,positive,negative) in enumerate(FIXTURES):
        a,b,c=norm[i*3:i*3+3]
        sim_good=float(np.dot(a,b));sim_bad=float(np.dot(a,c))
        rows.append({"tag":tag,"language":"it" if tag.startswith("it") else "en",
          "paraphrase_cosine":round(sim_good,5),"unrelated_cosine":round(sim_bad,5),
          "margin":round(sim_good-sim_bad,5),"correct_order":sim_good>sim_bad})
    report={"model_id":"TAI-004","pack_bytes":total,"pack_sha256":EXPECTED,
       "source_revision":SOURCE_REVISION,"all_cases":rows,
       "english_ordered":sum(x["correct_order"] for x in rows if x["language"]=="en"),
       "italian_ordered":sum(x["correct_order"] for x in rows if x["language"]=="it"),
       "scope":"three manually curated English and three Italian positive-vs-negative semantic triples; no held-out retrieval ground truth",
       "e4_android_tested":False,"rights_cleared_for_commercial":False}
    print(json.dumps(report,sort_keys=True,ensure_ascii=False),flush=True)
    print("FASTTRACK49_MODEL2VEC_EN_IT_REAL_SEMANTIC_MEASURED",flush=True)


if __name__=="__main__":
    main()
