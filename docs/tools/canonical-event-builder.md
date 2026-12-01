# Canonical Event Builder v1.0

Ce tool transforme un export JSON brut d'un compteur en couche canonique v1.0.

## Dépendance interne obligatoire

Le module déjà validé doit exister dans votre projet :

```text
src/meterwatch/contracts/
├── __init__.py
└── models.py
```

Le builder importe les contrats figés : `CanonicalManifest`, `CanonicalEvent` et `EventOccurrence`.
`AnalysisUnit` sera utilisé plus tard par `sequence_builder`.

## Tests unitaires

```bash
python -m unittest -v tests.test_canonical_event_builder
```

## Exécution réelle

```bash
python -m meterwatch.ingestion.canonical_events.tool run \
  --input-json "data/MTR1030712345671_MX100_VOLTA 1.json" \
  --analysis-id "analysis_001" \
  --output-root "data/processed"
```

Pour remplacer une sortie existante :

```bash
python -m meterwatch.ingestion.canonical_events.tool run \
  --input-json "data/MTR1030712345671_MX100_VOLTA 1.json" \
  --analysis-id "analysis_001" \
  --output-root "data/processed" \
  --overwrite
```

## Sorties

```text
data/processed/<analysis_id>/shared/
├── canonical_manifest.json
├── canonical_events.jsonl
├── event_occurrences.jsonl
└── canonicalization_report.json
```

Les trois premiers fichiers suivent les contrats figés. Le quatrième est un rapport technique de reconstruction/audit et ne modifie aucun contrat.

## Principe de reconstruction

Le tool ne fait **jamais** un `drop_duplicates(timestamp, event_id, event_name)` global.
Deux événements réellement répétés peuvent donc rester deux événements distincts.

Entre snapshots successifs, le builder reconnaît :

- snapshot identique ;
- croissance par append ;
- buffer circulaire plein avec rotation ;
- alignement de séquences ;
- rupture/faible overlap, traitée conservativement comme un reset.

Une même occurrence logique observée dans plusieurs snapshots devient un seul `CanonicalEvent` et plusieurs entrées de provenance dans `EventOccurrence`.

## Ordre global

Chaque logbook conserve son ordre reconstruit. Les différents logbooks sont fusionnés par un k-way merge qui utilise le timestamp uniquement pour choisir entre les têtes des logbooks. Il ne réordonne jamais l'intérieur d'un logbook ; un rollback observé dans l'ordre source n'est donc pas effacé par un tri chronologique global.

## Gros fichiers

Le parser stream les tableaux JSON avec la bibliothèque standard Python. Il ne charge donc pas intégralement en mémoire les exports de plusieurs centaines de Mo, et aucune dépendance de streaming supplémentaire n’est nécessaire.

## Validation d'une sortie existante

```bash
python -m meterwatch.ingestion.canonical_events.tool validate-output \
  --analysis-id "analysis_001" \
  --output-root "data/processed"
```
