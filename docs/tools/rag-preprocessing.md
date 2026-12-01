# RAG Preprocessing — Canonical v4

Cette version adapte `rag_preprocessing` à la nouvelle couche canonique.

## Nouvelle responsabilité

```text
canonical_manifest.json
canonical_events.jsonl
analysis_units.jsonl
        ↓
RAG_Preprocessing
        ↓
rag/sequence_views.jsonl
        ↓
Sequence_Query_Builder
```

Le tool **ne reconstruit plus de chunks/fenêtres indépendants**.

Les limites du core et du contexte viennent exclusivement de `AnalysisUnit`.

## Deux sorties distinctes

### 1. Sequence views

```text
data/processed/<analysis_id>/rag/sequence_views.jsonl
```

Chaque ligne contient :

- `analysis_unit_id`
- les 20 événements core dans l'ordre `event_index`
- le contexte before/after séparé
- une représentation structurée
- une représentation textuelle neutre
- des termes observés (`event_ids`, `event_names`, `log_types`, répétitions)

Aucune décision d'anomalie n'est faite ici.

### 2. Auxiliary context

Avec `--raw-json`, le tool extrait les informations non-event utiles au RAG :

- Load Profiles
- breaker state/mode
- error registers / raised error bits
- mesures courant/tension/énergie
- firmware / CRC
- autres tables ou scalaires non-event

Les Event Logs sont explicitement exclus : ils appartiennent déjà au
`CanonicalEvent Builder`.

```text
data/processed/<analysis_id>/rag/auxiliary/
├── catalog.json
├── scalar_changes.jsonl
└── blocks/
    └── aux_xxx__Load_Profile_With_Period_1.json
```

Politique v1 des données auxiliaires :

- les scalaires gardent un historique compact lorsqu'une valeur change ;
- les listes/tables gardent la dernière version observée comme artefact ;
- le JSON brut reste la source d'audit si une analyse ciblée plus ancienne est
  nécessaire.

## Tests unitaires

```bash
python -m unittest -v tests.test_rag_preprocessing
```

## Validation des entrées

```bash
python -m meterwatch.ingestion.rag_preprocessing.tool validate-input \
  --analysis-id "analysis_001" \
  --output-root "data/processed" \
  --raw-json "CHEMIN_VERS_LE_JSON_BRUT"
```

## Exécution complète

```bash
python -m meterwatch.ingestion.rag_preprocessing.tool run \
  --analysis-id "analysis_001" \
  --output-root "data/processed" \
  --raw-json "CHEMIN_VERS_LE_JSON_BRUT"
```

Si les sorties existent :

```bash
python -m meterwatch.ingestion.rag_preprocessing.tool run \
  --analysis-id "analysis_001" \
  --output-root "data/processed" \
  --raw-json "CHEMIN_VERS_LE_JSON_BRUT" \
  --overwrite
```

## Exécution sans contexte auxiliaire

Le core RAG peut être construit uniquement à partir de la couche canonique :

```bash
python -m meterwatch.ingestion.rag_preprocessing.tool run \
  --analysis-id "analysis_001" \
  --skip-auxiliary
```

## Validation finale

```bash
python -m meterwatch.ingestion.rag_preprocessing.tool validate-output \
  --analysis-id "analysis_001" \
  --output-root "data/processed"
```

## Invariants

1. `CanonicalEvent` est l'unique source des événements.
2. `AnalysisUnit` est l'unique source des limites de séquence.
3. Aucun sliding window n'est recréé.
4. Aucun tri par `event_timestamp` n'est effectué.
5. Le contexte before/after reste séparé du core.
6. Les Event Logs ne sont jamais dupliqués dans le contexte auxiliaire.
7. Aucun résultat DL/Fusion n'est lu pendant cette Phase 1.
8. Le prochain consumer est `sequence_query_builder`.
