# RTMonoDepth_s Indoor-Finetuning — Trainingsbericht

## Ausgangslage

Das Basismodell RTMonoDepth_s ist ein leichtgewichtiges CNN-Tiefenschätzungsmodell (~1,3M Parameter),
das auf dem KITTI-Datensatz (Außenaufnahmen, 0–80 m, Dashcam-Perspektive) vortrainiert wurde.
Ziel war die Anpassung auf Indoor-Aufnahmen für den Einsatz auf einem Raspberry Pi 5 in Echtzeit.

**Datenbasis:** 129 Indoor-Aufnahmen (iPhone)
**Ground-Truth-Tiefenkarten:** Pseudo-GT, erzeugt durch Inference des *Depth Anything V3 Nested*-Modells (0,5–8 m). Es handelt sich nicht um gemessene Tiefen (z. B. LiDAR), sondern um hochqualitative Modellvorhersagen eines deutlich größeren Transformer-Modells, die als Lehrersignal dienen (Knowledge Distillation).
**Aufteilung:** 115 Training / 14 Validierung
**Trainingsauflösung:** 192 × 640 px

**Verlustfunktion:** Scale-Invariant Log Loss (SILog):

```
L = sqrt( mean(d²) − 0.85 · mean(d)² ) · 10
    wobei d = log(pred) − log(gt)
```

---

## Architektur

```
[DepthEncoder]          conv1 → convs[0] → convs[1] → convs[2]
                        3→64     64→64      64→128     128→192
                        ~9k      ~74k       ~221k      ~553k Parameter

[DepthDecoder]          Multi-Scale Upsampling → Disparitätskarte
                        ~377k Parameter

[DepthRefinementHead]   4 × Conv2d (Eingang: Disparität + RGB)
                        Residual-Design, Zero-Init letzte Schicht
                        ~15k Parameter
```

---

## Durchläufe

### v1 — Refinement Head (Baseline)

**Ansatz:** Encoder und Decoder vollständig eingefroren. Ein neuer kleiner Refinement Head
(4 Conv-Layer, 32 Kanäle) wird auf dem frozen Backbone trainiert. Die letzte Schicht wird mit
Nullen initialisiert, sodass das Modell zu Beginn identisch zum Basismodell arbeitet.

```
Encoder:  frozen
Decoder:  frozen
Head:     lr = 1e-3   (15k Parameter)
```

**Ergebnis:**
- Val Loss: 4.819
- MAE: ~1.16 m

---

### v2 — Hintergrund-gewichteter Loss (gescheitert)

**Ansatz:** Hintergrundpixel (> 3 m) stärker bestrafen via log1p-Gewichtung, um die schwache
Hintergrundschätzung zu verbessern. Zusätzlich wurde der Head auf 64 Kanäle vergrößert.

**Problem:** Die Gewichtung erzeugte ein ~5,6× stärkeres Signal für Hintergrundpixel — zu aggressiv.
Das Modell kollabierte: alle Ausgaben konvergierten auf den Maximalwert (9,10 m). Der Durchlauf
wurde abgebrochen und die Gewichtung rückgängig gemacht.

---

### v3 — Decoder-Auftauen

**Ansatz:** Den Decoder mit sehr kleinem LR (1e-6) auftauen, damit er sich langsam an
Indoor-Tiefenverteilungen anpassen kann, ohne KITTI-Features zu vergessen (katastrophales
Vergessen). Head warm-started aus v1-Gewichten.

```
Encoder:  frozen
Decoder:  lr = 1e-6   (377k Parameter)  ← warm-start: KITTI-Gewichte
Head:     lr = 1e-3   (15k Parameter)   ← warm-start: v1-Gewichte
```

**Ergebnis:**
- Val Loss: 4.607  (−4,4 % gegenüber v1)
- MAE: 1.085 m
- Pearson r: 0.405

---

### v4 — Letzten Encoder-Block auftauen

**Ansatz:** Zusätzlich den letzten Encoder-Block (`convs[2]`, 128→192 Kanäle) mit sehr kleinem
LR (5e-8) auftauen. Dieser Block kodiert abstrakte, szenenspezifische Features (z. B. "Wand vs.
Straße"). Die frühen Blöcke (universelle Kanten/Texturen) bleiben eingefroren, da diese
domänenunabhängig sind. Decoder und Head warm-started aus v3-Gewichten.

```
Encoder conv1, convs[0], convs[1]:  frozen
Encoder convs[2]:                   lr = 5e-8   (553k Parameter)  ← letzte abstrakte Schicht
Decoder:                            lr = 1e-6   (377k Parameter)  ← warm-start: v3-Gewichte
Head:                               lr = 1e-3   (15k Parameter)   ← warm-start: v3-Gewichte
```

**LR-Scheduler:** StepLR mit Schritt 20, Faktor 0.1 (d. h. LRs sinken nach Epoche 20 und 40
jeweils um Faktor 10)

**Ergebnis:**
- Val Loss: 4.414  (−4,2 % gegenüber v3, −8,4 % gegenüber v1)
- RMSE: 1.365 m
- δ1 (Fehler < 25 %): 34,2 %
- δ2 (Fehler < 56 %): 64,0 %
- δ3 (Fehler < 95 %): 82,0 %
- AbsRel: 0.469

---

## Gesamtvergleich

| Version | Trainierbare Params | Val Loss | δ1    | δ2    | δ3    |
|---------|---------------------|----------|-------|-------|-------|
| v1      | 15k  (Head)         | 4.819    | ~29 % | ~58 % | ~78 % |
| v2      | 287k (Head+)        | Kollaps  | —     | —     | —     |
| v3      | 392k (Dec+Head)     | 4.607    | ~34 % | ~62 % | ~80 % |
| **v4**  | **945k (Enc+Dec+Head)** | **4.414** | **34,2 %** | **64,0 %** | **82,0 %** |

*Zum Vergleich: State-of-the-Art auf NYU Depth v2: δ1 ≈ 90 %, RMSE ≈ 0,35 m*

---

## Limitierung & Ausblick

Der δ1-Wert von 34 % (gegenüber ~90 % bei State-of-the-Art-Modellen) zeigt, dass der
Haupt-Bottleneck **nicht die Modellarchitektur** ist, sondern:

1. **Datenmenge:** 129 Bilder aus 2–3 Räumen sind deutlich zu wenig. Typische Indoor-Datensätze
   (NYU Depth v2: 47.000 Bilder aus 464 Räumen) ermöglichen wesentlich bessere Generalisierung.

2. **Szenen-Diversität:** Sequentielle Aufnahmen derselben Räume führen zu hoch korrelierten
   Trainingssamples. Das Modell lernt begrenzt zu generalisieren.

3. **Domänen-Gap:** Der KITTI-pretrained Encoder ist auf Außenszenen (0–80 m, Dashcam)
   optimiert — ein fundamentaler Unterschied zu Indoor-Aufnahmen (0,5–8 m, Frontkamera).

4. **Pseudo-GT statt echter Messung:** Die Tiefenkarten wurden durch das *Depth Anything V3
   Nested*-Modell erzeugt, nicht durch direkte Sensormessung. Damit enthält das Lehrersignal
   selbst Modellfehler, die das Schülermodell (RTMonoDepth_s) imitiert. Echter LiDAR oder
   strukturiertes Licht würde präzisere Supervisionssignale liefern.

**Empfehlung:** Mit 500+ Bildern aus 20+ verschiedenen Räumen und vollständig aufgetautem
Encoder wäre eine deutliche Verbesserung (δ1 > 60 %) realistisch.

**Deployment:** Das Modell wird als einzelne ONNX-Datei (~5 MB) exportiert und läuft mit
`onnxruntime` auf dem Raspberry Pi 5 ohne PyTorch-Abhängigkeit bei ~5–10 FPS.
