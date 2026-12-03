# FastTrack IA 5.6 — cinque modelli originali, cinque job paralleli, UNA PR

Coorte nuova 5/52, senza duplicare E3 preesistenti. Factory baseline gia risolta nel ciclo consecutivo. Qualunque gate E3 richiede dataset ufficiale, SHA delle sorgenti, artifact completo, inferenza dopo serializzazione, holdout genuino e scope dichiarato. NO E3 automatico da un workflow verde.

| Modello | Sorgente | Prova reale |
|---|---|---|
| TAI-012 XGBoost/LightGBM task-specific donor | UCI 267 Banknote Authentication (1.372 campioni reali, 4 features) | 5 stratified holdout originali, XGBoost micro serialization+reload, F1/ROC AUC |
| TAI-018 XGBoost micro predictor | UCI 186 Wine Quality red/white (6.497 campioni reali) | classificatore fisico-chimico di tipo rosso/bianco; 5 stratified holdout, F1/ROC AUC |
| TAI-020 TinyML autoencoder INT8 | UCI HAR originale (soggetti disgiunti, 561 features) | addestramento esclusivamente WALKING, ricostruzione e rilevamento attività altre, CPU INT8 |
| TAI-021 Custom keyword spotter INT8 | Google Mini Speech Commands registrazioni reali GO/STOP | training con speaker-disjoint split, FFT 400 features, modello TFLite INT8 completo, precision/recall/F1 |
| TAI-023 TinyML activity classifier INT8 | UCI HAR originale 7.352 train/2.947 test soggetti disgiunti | 6 attività (NON gesti arbitrari), Dense TFLite fully INT8, macro F1 ed accuratezza |

**No falsi ready-for-Android:** per TAI-012/018 i task scelti non sono telemetria Battery Guard o TrailPath, quindi qualunque E3 eventualmente assegnato è limitato al task ufficiale. TAI-020 autoencoder usa definizione di anomalia sperimentale, NON diagnosi di caduta. TAI-021 non è un wakeword always-on e non è equivalente a microWakeWord. TAI-023 predice 6 attività, NON riconosce gesti custom. Nessun E4/E5 o autorizzazione di uso commerciale.

Gli originali modelli addestrati sono file nativi creati dai workflow, con report JSON e asset raccolti negli artifact di Actions per 30 giorni. I pesi provenienti da TensorFlow sono totalmente quantizzati INT8 con output/input INT8 e parser/funzionalità originali mantenuti. I test decideranno gli E3 per singolo ID, non la quantità desiderata. Merge una sola volta dopo exact-head CI.
