# Build_Rebuild_Knowledge_Base v3 — multi-backend

Deux backends d'embeddings : Ollama local (`/api/embed`) ou `sentence-transformers` (en process, sans serveur).

## Backends

```text
ollama    -> API locale officielle POST /api/embed
```

Le builder génère toujours, pour chaque produit :

```text
knowledge_base/vector_db/<product>/
├── index.faiss
├── index.pkl
├── lexical_index.pkl
└── manifest.json
```

Le manifeste mémorise le backend, le modèle et l'URL utilisés. Le même index doit ensuite être interrogé avec la même configuration d'embedding.

## Tests unitaires

```bash
python -m unittest -v tests.test_build_rebuild_knowledge_base
```

Résultat attendu pour ce package : `Ran 8 tests ... OK`.

## Build avec Ollama local

```bash
python -m meterwatch.knowledge.kb.build \
  --root sample_data/knowledge_base \
  --products volta \
  --mode rebuild \
  --embedding-backend ollama \
  --embedding-model "nomic-embed-text:v1.5" \
  --ollama-host "http://localhost:11434" \
  --embedding-timeout 600
```

Le backend local n'appelle jamais le bootstrap TLS interne.
