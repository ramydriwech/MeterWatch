# Check_Knowledge_Base_Status v2

Le checker distingue désormais la disponibilité de chaque chemin :

```text
semantic
exact
lexical
hybrid
```

Une ancienne base contenant seulement `index.faiss` et `index.pkl` reste `ready`, mais `lexical` et `hybrid` sont signalés comme indisponibles avec une action facultative de rebuild.

## Tests unitaires

```bash
python -m unittest -v tests.test_check_knowledge_base_status
```

## Test réel

```bash
python -m meterwatch.knowledge.kb.status \
  --root knowledge_base \
  --products volta \
  --skip-faiss-load-check
```

Retirer `--skip-faiss-load-check` dans l'environnement où `faiss` est installé.
