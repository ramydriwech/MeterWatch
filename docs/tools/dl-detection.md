# DL Detection v2 — canonical aligned

Cette version adapte `DL_Detection` à la couche canonique commune.

## Changement principal

Ancien flux :

```text
X_inference_seq.npy + window_indices.npy
        ↓
DL model
        ↓
sequence_idx / row_idx
```

Nouveau flux :

```text
AnalysisUnit v1.0
        ↓
DL_Preprocessing canonical aligned
        ↓
X_inference_seq.npy
+ analysis_unit_ids.json
+ window_event_indices.npy
        ↓
DL_Detection v2
        ↓
DLDetectionResultV1 par AnalysisUnit
```

`DL_Detection` ne crée et ne trie aucune séquence. Il valide que chaque tenseur
correspond exactement à `AnalysisUnit.event_indices` avant l'inférence.

## Primary output pour la Fusion

```text
data/processed/<analysis_id>/dl/detection/
├── dl_detection_results.jsonl   # 1 résultat pour CHAQUE AnalysisUnit
├── dl_anomalies.jsonl           # sous-ensemble anomalous uniquement
├── recon_errors.npy
├── window_scores.csv
├── event_scores.csv             # diagnostic/compatibilité
├── anomalies.csv                # diagnostic/compatibilité
├── dl_detection_summary.json
├── anomaly_summary.json         # alias compatibilité
└── dl_detection_report.json
```

La Fusion devra utiliser `dl_detection_results.jsonl`, pas `event_scores.csv`.

Chaque ligne suit `DLDetectionResultV1` et contient notamment :

```json
{
  "analysis_unit_id": "seq_00042",
  "sequence_index": 42,
  "event_indices": [210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223, 224, 225, 226, 227, 228, 229],
  "score": {
    "reconstruction_error": 0.4812,
    "score_kind": "reconstruction_mse",
    "higher_is_more_anomalous": true
  },
  "decision": {
    "is_anomaly": true,
    "threshold": 0.4458,
    "threshold_mode": "percentile",
    "threshold_percentile": 95.0
  }
}
```

Attention : `reconstruction_error` est un score d'erreur, **pas une probabilité**.

## Tests unitaires

```bash
python -m unittest -v tests.test_dl_detection
```

## Valider le modèle

```bash
python -m meterwatch.detection.dl_detection.tool validate-model
```

## Valider les entrées canonical-aligned

```bash
python -m meterwatch.detection.dl_detection.tool validate-input \
  --analysis-id "analysis_001" \
  --output-root "data/processed"
```

La validation vérifie l'égalité exacte :

```text
sequence[i]
↔ analysis_unit_ids[i]
↔ window_event_indices[i]
↔ analysis_units[i].event_indices
```

## Exécuter

```bash
python -m meterwatch.detection.dl_detection.tool run \
  --analysis-id "analysis_001" \
  --output-root "data/processed"
```

CPU explicite :

```bash
python -m meterwatch.detection.dl_detection.tool run \
  --analysis-id "analysis_001" \
  --output-root "data/processed" \
  --device cpu
```

Pour une réanalyse DL guidée plus tard :

```bash
python -m meterwatch.detection.dl_detection.tool run \
  --analysis-id "analysis_001" \
  --iteration 2 \
  --overwrite
```

## Valider les résultats

```bash
python -m meterwatch.detection.dl_detection.tool validate-output \
  --analysis-id "analysis_001" \
  --output-root "data/processed"
```

`validate-output` recroise chaque `DLDetectionResultV1` avec le contrat
`AnalysisUnit v1.0`.

## Compatibilité

`event_scores.csv`, `anomalies.csv`, `event_scores.npy` et
`event_window_counts.npy` restent produits pour conserver l'ancien workflow de
diagnostic. Leur granularité est événement/feature-row. Le nouveau contrat de
Fusion est, lui, strictement **par AnalysisUnit**.
