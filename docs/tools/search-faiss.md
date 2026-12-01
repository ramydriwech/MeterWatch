# Search_FAISS v4 — multi-backend

Cette version conserve les quatre modes :

```text
semantic -> FAISS + backend d'embedding enregistré dans manifest.json
exact    -> recherche exacte dans index.pkl
lexical  -> BM25 dans lexical_index.pkl
hybrid   -> semantic + lexical, fusionnés par Reciprocal Rank Fusion
```

Le mode `semantic` ou `hybrid` lit automatiquement dans `manifest.json` :

```text
embedding.backend
embedding.model
embedding.base_url / embedding.host
```

Il choisit ensuite :

```text
ollama    -> API locale officielle POST /api/embed
```

## Tests unitaires

```bash
python -m unittest -v tests.test_search_faiss
```

Résultat attendu pour ce package : `Ran 14 tests ... OK`.

## Validation de l'index

```bash
python -m meterwatch.knowledge.search_faiss.tool validate-index \
  --product volta \
  --knowledge-base-root sample_data/knowledge_base \
  --inspect-faiss
```

## Recherche sémantique locale

Le manifeste suffit normalement ; aucun argument d'embedding n'est nécessaire :

```bash
python -m meterwatch.knowledge.search_faiss.tool run \
  --analysis-id local_semantic \
  --product volta \
  --search-mode semantic \
  --query "clock rollback after power restoration" \
  --knowledge-base-root sample_data/knowledge_base \
  --top-k 10
```

## Recherche hybride locale

```bash
python -m meterwatch.knowledge.search_faiss.tool run \
  --analysis-id local_hybrid \
  --product volta \
  --search-mode hybrid \
  --query "MX100 firmware verification failed after restart" \
  --knowledge-base-root sample_data/knowledge_base \
  --top-k 10
```

Les options `--embedding-backend`, `--embedding-model` et `--ollama-host` ne servent que pour une dérogation explicite. Une configuration différente du manifeste est refusée sauf avec `--allow-embedding-override`.
