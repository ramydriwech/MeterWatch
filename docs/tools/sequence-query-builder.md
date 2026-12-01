# Sequence Query Builder v2.4 — Neutral, Complete & Diagnosable LLM Query Formulator

Cette version remplace la génération déterministe de `question`/`goal` par une génération LLM contrôlée.

```text
Sequence View + facts
        ↓
Deterministic Context Builder
        ↓
LLM Query Formulator
        ↓
question + goal
        ↓
Deterministic Guardrails
        ↓
Knowledge Agent
```

Le Query Builder répond à **« quelle connaissance manque pour interpréter les observations, et quelle question autonome faut-il poser pour l'obtenir ? »**. Le `goal` exprime uniquement ce besoin informationnel. Le Knowledge Agent Planner reste seul responsable de **« où et comment chercher ? »**.

## Point architectural critique

Le Knowledge Agent ne reçoit pas la séquence. La question doit donc nommer explicitement les événements/IDs pertinents, le produit et le type de compteur.

Interdit :

```text
What does this sequence mean?
Does the observed sequence require explanation?
Search Jira for similar incidents.
Retrieve the exact event definition.
```

Attendu :

```text
For product VOLTA and meter type MX100, what documented event semantics apply
to event 1 (Power Down), event 21 (Power failure grid), and event 2 (Power Up),
including whether a documented relationship exists between them and whether
log-entry order is guaranteed to be chronological?
```

## Backends LLM

Le paramètre est :

```text
--llm-backend ollama
```

### Ollama local

Modèle par défaut :

```text
qwen3:4b-instruct
```

```bash
ollama pull qwen3:4b-instruct

python -m meterwatch.knowledge.query_builder.tool build-one \
  --analysis-id "analysis_001" \
  --analysis-unit-id "seq_00042" \
  --llm-backend ollama
```

## Phase 1

```bash
python -m meterwatch.knowledge.query_builder.tool run \
  --analysis-id "analysis_001" \
  --output-root "data/processed" \
  --llm-backend ollama
```

Avant de lancer toutes les séquences, smoke test :

```bash
python -m meterwatch.knowledge.query_builder.tool run \
  --analysis-id "analysis_001" \
  --output-root "data/processed" \
  --llm-backend ollama \
  --limit 3 \
  --overwrite
```

## Phase 2 — guided reanalysis

Le Fusion Agent fournit uniquement un knowledge gap :

```json
{
  "schema_version": "1.0",
  "analysis_unit_id": "seq_00042",
  "reason": "...",
  "information_needed": ["..."],
  "focus_terms": ["..."]
}
```

Puis :

```bash
python -m meterwatch.knowledge.query_builder.tool build-one \
  --analysis-id "analysis_001" \
  --analysis-unit-id "seq_00042" \
  --mode guided_reanalysis \
  --iteration 2 \
  --guidance-json "examples/guided_reanalysis_guidance.example.json" \
  --llm-backend ollama \
  --write-output
```

## Guardrails

Une sortie LLM est rejetée et régénérée si elle :

- utilise `this sequence`, `observed sequence`, `these events`, etc. ;
- impose Jira/FAISS/specs ou une stratégie de retrieval ;
- demande une décision d'anomalie/normalité ;
- suppose qu'une relation, dépendance, interdependence ou séquence opérationnelle existe ;
- suppose qu'un ordre valide, une contrainte temporelle ou une limite de répétition existe ;
- ignore un aspect informationnel déterminé par les faits observés (répétition, timestamps partagés, ordre du log) ;
- ignore silencieusement un log group distinct dans une fenêtre multi-log ;
- omet product/meter type connus ou les event anchors nécessaires ;
- ne retourne pas du JSON strict `question + goal`.

La V2.4 conserve la liste interne `required_information_aspects` dérivée de faits objectifs. Elle n'est pas ajoutée au contrat `SequenceQueryRequest`; elle sert uniquement au prompt et aux guardrails pour rendre les questions plus complètes et plus cohérentes entre fenêtres similaires.

Deux tentatives LLM sont autorisées par défaut (`--max-generation-attempts 2`). Avant de consommer la seconde, la V2.4 neutralise localement les formulations de `goal` réparables et complète les aspects informationnels déterministes manquants. Le second appel LLM est donc réservé aux défauts substantiels restants. Après épuisement des tentatives, le fallback déterministe neutre reste automatique.

Le report de run inclut aussi les diagnostics de retry sans modifier `SequenceQueryRequest` :

```text
retry_count
retried_sequence_count
retried_analysis_unit_ids
retry_reasons_by_analysis_unit
```

Ces champs permettent d'identifier exactement quel guardrail a déclenché une seconde tentative LLM.

Le fallback peut être désactivé uniquement pour le debug :

```text
--no-deterministic-fallback
```

## Sortie v2

```text
data/processed/<analysis_id>/rag/query_requests.jsonl
```

`SequenceQueryRequest.schema_version = "2.0"`.

Les anciennes décisions de retrieval sont supprimées :

```text
retrieval_hints
preferred_sources
exact_terms
topics
```

Elles sont remplacées par `context_facts`, qui contient uniquement des faits auditables.

## Tests

```bash
pip install -e ".[all]"
python -m unittest -v tests.test_sequence_query_builder
```
