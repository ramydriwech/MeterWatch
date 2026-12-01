# Sequence Builder v1.0

`Sequence_Builder` transforme les événements canoniques produits par
`canonical_event_builder` en unités communes d'analyse `AnalysisUnit v1.0`.

## Rôle dans l'architecture

```text
Raw JSON
   ↓
Canonical Event Builder
   ↓
canonical_events.jsonl
   ↓
Sequence Builder
   ↓
analysis_units.jsonl
   ├── DL branch
   └── RAG / LLM branch
```

Le Sequence Builder est **le seul composant qui construit les core sequences**.
Les branches DL et RAG/LLM ne doivent pas recréer leurs propres fenêtres.

## Contrat v1

Les paramètres d'alignement du core sont volontairement figés :

```text
window_size = 20
stride      = 5
```

Le contexte supplémentaire reste séparé du core :

```text
context_before = 5  (défaut)
context_after  = 5  (défaut)
```

`context_before` et `context_after` sont configurables sans modifier le core
de 20 événements.

## Tests unitaires

```bash
python -m unittest -v tests.test_sequence_builder
```

## Exécution réelle

Le `canonical_event_builder` doit avoir déjà produit :

```text
data/processed/<analysis_id>/shared/
├── canonical_manifest.json
├── canonical_events.jsonl
└── event_occurrences.jsonl
```

Puis :

```bash
python -m meterwatch.ingestion.sequences.tool run \
  --analysis-id "analysis_001" \
  --output-root "data/processed"
```

Résultat :

```text
data/processed/analysis_001/shared/
├── canonical_manifest.json
├── canonical_events.jsonl
├── event_occurrences.jsonl
├── analysis_units.jsonl
└── sequence_build_report.json
```

## Valider une sortie déjà générée

```bash
python -m meterwatch.ingestion.sequences.tool validate-output \
  --analysis-id "analysis_001" \
  --output-root "data/processed"
```

## Modifier uniquement le contexte auxiliaire

Exemple :

```bash
python -m meterwatch.ingestion.sequences.tool run \
  --analysis-id "analysis_001" \
  --context-before 10 \
  --context-after 10 \
  --overwrite
```

Le core reste toujours :

```text
20 événements, stride 5
```

## Enregistrer ensuite les AnalysisUnit dans Analysis_State_Shared_Memory v2

Après avoir initialisé la Shared Memory v2 :

```bash
python -m meterwatch.memory.analysis_state.tool register-analysis-units \
  --analysis-id "analysis_001" \
  --output-root "data/processed" \
  --analysis-units-jsonl "data/processed/analysis_001/shared/analysis_units.jsonl" \
  --manifest-path "data/processed/analysis_001/shared/canonical_manifest.json" \
  --events-path "data/processed/analysis_001/shared/canonical_events.jsonl" \
  --occurrences-path "data/processed/analysis_001/shared/event_occurrences.jsonl"
```

La Shared Memory récupère alors les références de séquences, `sequence_count`,
`window_size=20` et `stride=5`.

## Invariants

1. `event_index` n'est jamais recalculé.
2. `event_timestamp` n'est jamais utilisé pour trier les événements.
3. `event_indices` préserve exactement l'ordre canonique.
4. Une AnalysisUnit contient exactement 20 événements core.
5. Le stride est exactement 5.
6. Aucune fenêtre core partielle n'est produite.
7. Le contexte before/after n'appartient pas au core.
8. Les IDs sont stables : `seq_00000`, `seq_00001`, ...
