# FastTrack 6.4 — Doppia certificazione YOLO Nano interno INT8, solo E3 Linux

**Data:** 2026-12-04. **Decisione:** TAI-010 YOLO11n e TAI-014 YOLOv8n E0 → E3 tecnici *solo* sul comportamento originale testato in Linux. **Entrambi restano in HOLD commerciale**: `license=AGPL-3.0-or-enterprise`, `catalog_status=hold`, `license_status=review_required`. Non integrare in utility proprietarie senza autorizzazione del titolare o altra via di piena conformità.

## Artefatti originali e dimostrazione ripetibile

Due modelli pretrained originali caricati direttamente dai release assets ufficiali `ultralytics/assets@v8.3.0`, SHA256 di ciascuno verificato. Converted to TFLite static `int8=True`, calibrati con **4 immagini originali COCO8 train** e testati su **4 immagini indipendenti COCO8 val** con box human-annotated, tramite vero runtime TFLite CPU. Exporter `ultralytics==8.3.100`, immagini 320x320. **Input e output `float32`**: i tensori interni sono `int8`/ `uint8`, non è una pipeline full-INT8 I/O.

| Metrica | TAI-010 YOLO11n | TAI-014 YOLOv8n |
|---|---:|---:|
| Origine dei pesi | [Official yolo11n.pt](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt) | [Official yolov8n.pt](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt) |
| SHA256 pesi originali | `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1` | `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36` |
| TFLite quantizzato (bytes) | 2.835.657 | 3.280.355 |
| SHA256 artefatto TFLite | `674bfabfde8c2f4cb15bd8f0c26707f8d595185199f402b2e79b5afd61e4eb4a` | `1adfeb9ad3eeb6c803c6ff1f5b9bb5f1cd8f071a03f058341f1b7b7a7d36e8d6` |
| Tensori INT8 interni | 196 | 162 |
| mAP@50 COCO8 val (4 immagini) | 0,568857 | 0,609268 |
| mAP@50:95 COCO8 val (4 immagini) | 0,350164 | 0,367699 |
| Esito gate lab (`mAP@50>=0,10`, `mAP@50:95>=0,03`) | PASS | PASS |

[Run originale GitHub Actions #47343617151: ENTRAMBI i job PASS](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47343617151) su commit esatto `9c6199a46aa3376851924b2ca714f8fe1a066914`; anche [audit catalogo #47343617172 PASS](https://github.com/riccardopinato/App-Factory-AI-Models/actions/runs/47343617172). [Script](../scripts/fasttrack62_yolo_int8_original.py), [workflow](../.github/workflows/fasttrack62-yolo-original-int8.yml).

## Limiti

Quattro immagini valutate non costituiscono un benchmark COCO statisticamente affidabile o rappresentativo: le performance non sono direttamente comparabili al mAP COCO val2017 standard. La pipeline di conversione è quantizzata **internamente** ma con I/O float32. I checkpoint TFLite sono sotto 10.000.000B ciascuno, **ma runtime TFLite, librerie di preprocess, NMS, classi e APK Android sono esclusi**. Nessun dispositivo Android fisico, E4, E5, validazione produttiva o review commerciale realizzata. **Le licenze originali AGPL-3.0/Enterprise mantengono le due voci in HOLD per integrazione nelle app**, indipendentemente da E3 tecnico.

Stato proposto di 52 ID: 13 E0, 0 E1, 1 E2 HOLD, **38 E3 tecnici Linux**, zero E4/E5.
