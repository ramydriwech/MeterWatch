# Canonical Contracts v1.0

Package Python/Pydantic officiel pour les quatre contrats canoniques figés :

- `CanonicalManifest`
- `CanonicalEvent`
- `EventOccurrence`
- `AnalysisUnit`

## Tests

```bash
python -m unittest -v tests.test_models
```

## Principes v1.0

- `extra="forbid"` : tout champ non prévu est rejeté.
- `schema_version` est strictement fixé à `"1.0"` pour les contrats qui le portent.
- `AnalysisUnit.event_indices` doit être contigu, sans doublon, et sa longueur doit être égale à `window_size`.
- Le contexte ne peut pas chevaucher le cœur de la séquence.
- Les validations globales entre fichiers (unicité globale des IDs, cohérence `event_count`, références croisées) seront réalisées dans la couche de validation des tools, pas dans ces modèles locaux.
