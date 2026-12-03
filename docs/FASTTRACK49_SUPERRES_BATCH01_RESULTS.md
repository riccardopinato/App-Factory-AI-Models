# Fast Track IA 4.9 — Primo benchmark di consolidamento FSRCNN / ESPCN

**Data:** 2026-12-03 · **Tipo di prova:** test *reale* su Linux CPU, checkpoint originali SHA-256 verificati, **non** prova Android o benchmark generalizzabile. [Esecuzione sorgente / PR #30](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47122711199).

## Metodologia (senza cherry-picking)
- **Due fotografie originali indipendenti**: Google `portrait.jpg` SHA256 `a6f11efaa834706db23f275b6115058fa87fc7f14362681e6abe14e82749de3e`; Google `woman_hands.jpg` SHA256 `70cbeb38e198c9862202e0979c21a99b40ca980d3e7b250176c85b1636a40f12`.
- **Tre ritagli da 384×384 per ciascuna foto**, posizioni alto-sinistra, centro, basso-destra. I sei ritagli NON sono sei immagini indipendenti e i risultati potrebbero essere correlati.
- Downsampling `INTER_AREA` a 128×128; ricostruzione ×3 con interpolazione bicubica OpenCV e modelli originali FSRCNN / ESPCN in `.pb` a CPU. PSNR e SSIM calcolati sulla stessa immagine 384×384 originale.
- Modelli invariati: TAI-045 FSRCNN frozen graph 40.093 byte, TAI-046 ESPCN 92.226 byte. I pesi NON sono TFLite INT8, non sono redistribuiti nel repository. PSNR/SSIM sono metriche di fedeltà pixel, non valutazione percettiva universale.

## Tutti i risultati aggregati

| Modello | Delta PSNR medio vs bicubica | Delta SSIM medio | Vittorie PSNR | Vittorie SSIM |
|---|---:|---:|---:|---:|
| FSRCNN x3 — TAI-045 | **−0,24088 dB** | **−0,008348** | **3/6** | **1/6** |
| ESPCN x3 — TAI-046 | **+0,74257 dB** | **−0,003464** | **4/6** | **2/6** |

Esempio dei peggioramenti esplicitamente registrati: **FSRCNN su top-left di woman_hands** ha delta PSNR **−2,41909 dB**; ESPCN su top-left di portrait registra **−0,16307 dB**. I dati originali per tutti i casi sono negli output JSON dei due job.

## Conclusione di certificazione

- I due checkpoint **restano E3 esclusivamente per inferenza funzionale originale nei limiti già testati**: non serve falsamente declassarli a E0, ma E3 non implica alcuna superiorità qualitativa universale.
- Entrambi **non sono idonei ad essere presentati come miglioramento fotografico garantito**. Se si integrasse una funzione sperimentale, il confronto con bicubica e l'anteprima prima/dopo sarebbero obbligatori.
- **Non promuovere a E4/E5** senza dataset distinti e indipendenti (almeno contenuti fotografici vari, inclusi texture, testo e volti), analisi di artefatti, misure su telefono ARM64, benchmark memoria e latenza, compatibilità dei `.pb` in runtime mobile e approvazione dei diritti per gli esatti pesi.
- Non interpretare 6/6 test eseguiti come 6/6 miglioramenti; un job PASS significa **test riproducibile con metriche valide e regressioni documentate**, non qualità superiore.

**Prossimi test:** proseguire con le altre famiglie E3 e con E1/E2. Il catalogo è congelato a 52 ID; nessun nuovo modello è stato introdotto.
