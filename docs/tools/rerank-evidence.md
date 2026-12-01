# Rerank_Evidence

`Rerank_Evidence` reclasse les preuves produites par :

- `Search_FAISS` (`results`),
- `Search_Jira` (`results`),
- `Expand_Evidence_Context` (`items`).

Le tool ne fait ni retrieval, ni raisonnement LLM, ni décision d'anomalie. Il fusionne les preuves, supprime les doublons, préfère le contexte étendu et renvoie un classement traçable.

## Modes

- `lexical` : TF-IDF mots/bigrammes + TF-IDF caractères + couverture des termes + correspondance exacte. Aucun modèle à télécharger.
- `cross_encoder` : reranking avec un CrossEncoder Sentence Transformers explicitement fourni.
- `hybrid` : combinaison lexical + CrossEncoder + faible prior de rang initial.
- `auto` : `hybrid` si un modèle CrossEncoder est fourni, sinon `lexical`.

Le mode par défaut est `lexical`, afin que le tool fonctionne hors ligne immédiatement.

## Tests

```bash
python -m unittest -v tests.test_rerank_evidence
```

## Exemple lexical hors ligne

```bash
python -m meterwatch.knowledge.rerank.tool run \
  --analysis-id run_001 \
  --product volta \
  --query "clock rollback after power restoration" \
  --evidence-json "data/processed/run_001/rag/retrieval/faiss_search_x.json" \
  --evidence-json "data/processed/run_001/rag/retrieval/jira_search_y.json" \
  --evidence-json "data/processed/run_001/rag/retrieval/context_expansion_z.json" \
  --rerank-mode lexical \
  --top-k 5
```

## CrossEncoder optionnel

Télécharger ou placer un modèle compatible, puis :

```bash
python -m meterwatch.knowledge.rerank.tool run \
  --analysis-id run_001 \
  --query "clock rollback after power restoration" \
  --evidence-json "data/processed/run_001/rag/retrieval/context_expansion_z.json" \
  --rerank-mode cross_encoder \
  --cross-encoder-model "models/ms-marco-MiniLM-L-6-v2" \
  --top-k 5
```

## Sortie

```text
data/processed/<analysis_id>/rag/retrieval/evidence_rerank_<rerank_id>.json
```

Chaque résultat contient notamment :

- `rerank_score`,
- `score_components`,
- `source_type` et `ref_id`,
- `original_rank` et `original_score`,
- `content_kind`,
- `origins`,
- le contexte étendu lorsqu'il était disponible.

## Intégration future

Le Knowledge Agent construira la requête à partir de la shared memory et passera explicitement les sorties des retrievers. `Rerank_Evidence` ne lit pas directement la shared memory.
