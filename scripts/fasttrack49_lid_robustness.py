#!/usr/bin/env python3
"""Source-locked fastText LID: difficult short and mixed-language probes.

Deliberately log every error, no cherry picking, no new certification level.
"""
import hashlib
import json
import tempfile
from pathlib import Path
from scripts.fasttext_lid_smoke import download_model

EXPECTED_SHA="8f3472cfe8738a7b6099e8e999c3cbfae0dcd15696aac7d7738a8039db603e83"
SHORT={
 "it":["ciao","grazie","buongiorno","come stai"],
 "en":["hello","thanks","good morning","how are you"],
 "es":["hola","gracias","buenos días","cómo estás"],
 "fr":["bonjour","merci","bonne nuit","comment ça va"],
 "de":["hallo","danke","guten Morgen","wie geht es dir"],
 "pt":["olá","obrigado","bom dia","como você está"],
}
MIXED=[
 ("it_en","Ciao, I will see you tomorrow."),
 ("en_it","See you domani, grazie!"),
 ("es_en","Hola, thanks for your message."),
 ("fr_en","Bonjour, please send the documents."),
 ("de_en","Danke, see you next week."),
 ("pt_en","Obrigado, let's meet at noon."),
]


def main():
    import fasttext
    payload,sha=download_model(EXPECTED_SHA)
    with tempfile.TemporaryDirectory() as work:
        path=Path(work)/"locked.ftz"
        path.write_bytes(payload)
        model=fasttext.load_model(str(path))
        observed=[]
        for language,cases in SHORT.items():
            for case in cases:
                predicted,confidence=model.predict(case,k=1)
                got=predicted[0].removeprefix("__label__")
                observed.append({"type":"short","expected":language,
                  "text":case,"predicted":got,"confidence":round(float(confidence[0]),5),
                  "correct":got==language})
        mixed=[]
        for tag,case in MIXED:
            predicted,confidence=model.predict(case,k=1)
            mixed.append({"type":"mixed_no_unique_ground_truth","tag":tag,
               "text":case,"predicted":predicted[0].removeprefix("__label__"),
               "confidence":round(float(confidence[0]),5)})
    wins=sum(r["correct"] for r in observed)
    report={"model_id":"TAI-001","model_bytes":len(payload),"model_sha256":sha,
       "short_case_count":len(observed),"short_correct":wins,
       "short_accuracy_on_curated_fixture":round(wins/len(observed),4),
       "short_cases":observed,"mixed_cases":mixed,
       "scope":"24 short manually curated 6-locale sentences, six mixed-language ambiguity probes; no independent corpus or device performance",
       "e3_previously_certified":True,"e4_tested":False,"commercial_release_reviewed":False}
    print(json.dumps(report,ensure_ascii=False,sort_keys=True),flush=True)
    print("FASTTRACK49_LID_SHORT_MIXED_MEASURED_WITH_ALL_ERRORS",flush=True)


if __name__=="__main__":
    main()
