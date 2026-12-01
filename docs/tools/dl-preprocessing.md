# DL_Preprocessing v4 — Canonical / AnalysisUnit aligned

Cette version adapte le preprocessing DL à la nouvelle couche canonique.

## Changement principal

Avant :

```text
JSON brut
  -> Excel
  -> raw events
  -> features
  -> scaling/PCA
  -> DL_Preprocessing recrée ses sliding windows
```

Maintenant :

```text
canonical_manifest.json
canonical_events.jsonl
analysis_units.jsonl
          ↓
DL_Preprocessing
          ↓
features + scaling/PCA
          ↓
les séquences sont DEREFERENCEES depuis AnalysisUnit.event_indices
          ↓
X_inference_seq.npy
```

**DL_Preprocessing ne crée plus de fenêtres.** `Sequence_Builder` est désormais
l'unique source de vérité pour `window_size=20`, `stride=5` et les bornes de
chaque séquence.

## Pourquoi on conserve un calcul de features en ordre temporel

L'ancien pipeline entraîné calcule ses deltas, rolling statistics et EWMA dans
l'ordre des timestamps. Cette sémantique est conservée pour ne pas modifier
brutalement les features attendues par le modèle entraîné.

Chaque ligne conserve cependant `event_index`. Après PCA + scaling, le tensor de
chaque séquence est reconstruit en suivant exactement :

```text
AnalysisUnit.event_indices
```

Ainsi :

```text
feature computation order = timestamp order (legacy DL semantics)
model sequence order       = canonical AnalysisUnit order
```

## Entrées attendues

```text
data/processed/<analysis_id>/shared/
├── canonical_manifest.json
├── canonical_events.jsonl
├── event_occurrences.jsonl
└── analysis_units.jsonl
```

`event_occurrences.jsonl` n'est pas chargé par le DL preprocessing : il reste
réservé à l'audit/provenance.

## Tests unitaires

```bash
python -m unittest -v tests.test_dl_preprocessing
```

## Valider les artefacts entraînés

```bash
python -m meterwatch.detection.dl_preprocessing.tool validate-artifacts
```

## Valider les entrées canoniques

```bash
python -m meterwatch.detection.dl_preprocessing.tool validate-input \
  --analysis-id "analysis_001" \
  --output-root "data/processed"
```

## Exécution réelle

```bash
python -m meterwatch.detection.dl_preprocessing.tool run \
  --analysis-id "analysis_001" \
  --output-root "data/processed"
```

Pour remplacer un ancien dossier `dl/` :

```bash
python -m meterwatch.detection.dl_preprocessing.tool run \
  --analysis-id "analysis_001" \
  --output-root "data/processed" \
  --overwrite
```

## Sorties

```text
data/processed/<analysis_id>/dl/
├── tabular/
│   └── raw_events_inference.parquet
├── features/
│   ├── features_inference.parquet
│   ├── features_schema_inference.csv
│   └── feature_meta_inference.json
├── arrays/
│   ├── X_inference_scaled.npy
│   ├── X_inference_seq.npy
│   ├── window_indices.npy
│   ├── window_event_indices.npy
│   ├── window_idx_inference.pkl
│   ├── analysis_unit_ids.json
│   └── sequence_alignment.jsonl
├── diagnostics/
│   └── canonical_alignment_and_feature_diagnostics.json
└── dl_preprocessing_report.json
```

### `window_indices.npy`

Contient les indices des lignes du fichier `features_inference.*`. Il est gardé
pour que le `DL_Detection` actuel continue de fonctionner avant son adaptation.

### `window_event_indices.npy`

Contient les vrais `CanonicalEvent.event_index` de chaque `AnalysisUnit`.
C'est ce fichier qui matérialise le nouvel alignement inter-branches.

### `analysis_unit_ids.json`

Exemple :

```json
[
  "seq_00000",
  "seq_00001",
  "seq_00002"
]
```

La position `i` correspond exactement à `X_inference_seq[i]`.

## Invariants

1. Le preprocessing ne réassigne jamais `event_index`.
2. Il ne construit aucune sliding window.
3. Le nombre de lignes DL reste égal au nombre de `CanonicalEvent`.
4. Chaque `X_inference_seq[i]` correspond exactement à une `AnalysisUnit`.
5. Le core contient 20 événements et le stride contractuel est 5.
6. L'ordre du tensor suit `AnalysisUnit.event_indices`, même si les features ont
   été calculées en ordre timestamp.
7. `window_indices.npy` reste disponible uniquement comme bridge de compatibilité
   avec le `DL_Detection` actuel.
