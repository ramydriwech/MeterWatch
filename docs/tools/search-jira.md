# Search_Jira

`Search_Jira` is a read-only retrieval tool for historical Jira CSV exports. It
returns structured Jira evidence to the Knowledge Agent. It never creates,
updates, closes or comments on Jira issues and it does not use Jira credentials.

## Why it is separate from Search_FAISS

- `Search_FAISS` searches product specifications, rules and event documents.
- `Search_Jira` searches historical incidents, tests, resolutions and validated
  RAG tickets exported from Jira.
- The Knowledge Agent chooses one path or combines both paths.

## Supported CSV shapes

The loader normalizes common Jira export variations, including:

```text
Issue key | Summary | Description | Priority | Labels | Labels.1 | ...
issue key | Summary | RAG_TEXT
```

It accepts one or several CSVs. When the same issue key exists in multiple
files, rows are merged and `RAG_TEXT` is preferred over `Description` for the
retrieval body. Labels and source-file references are combined.

## Search modes

### `exact`

Case-insensitive exact matching over issue key, issue ID, summary, body, labels,
priority, product and meter type. Short numeric and alphanumeric identifiers use
boundaries, so event code `68` does not match `680`.

Use it for:

- `METERVOLTA-5465`;
- event code `68`;
- an exact event name;
- a firmware version or technical identifier.

### `text`

Runtime lexical ranking that combines:

- word TF-IDF with unigrams and bigrams;
- character TF-IDF for technical spelling variations;
- query-token coverage;
- exact-match bonuses.

This mode does not require an external lexical index and does not change the
knowledge-base builder.

### `semantic`

Optional SentenceTransformer cosine-similarity search. It is compatible with the
legacy matching approach but returns the top-k evidence rather than only one
best match. Embeddings can be cached under `data/cache/search_jira/` so repeated
agentic retrieval does not re-encode the Jira corpus on every call.

### `auto`

A deterministic router:

- technical identifiers and issue keys -> `exact`;
- natural-language questions -> `text`;
- if an exact technical search returns too few results, it can fall back to
  `text`.

The Knowledge Agent can still choose an explicit mode when it has a retrieval
plan.

## Tests

```bash
python -m unittest -v tests.test_search_jira
```

## Validate Jira exports

One file:

```bash
python -m meterwatch.knowledge.search_jira.tool validate-dataset \
  --jira-csv "sample_data/jira/jira_past_issues_RAG_text.csv"
```

Several files:

```bash
python -m meterwatch.knowledge.search_jira.tool validate-dataset \
  --jira-csv "sample_data/jira/jira_past_issues.csv" \
  --jira-csv "sample_data/jira/jira_past_issues_RAG_text.csv" \
  --jira-csv "sample_data/jira/Jira+spec_rag.csv"
```

With no `--jira-csv`, every CSV directly under `sample_data/jira/` is loaded and
deduplicated by issue key.

## Exact searches

Issue key:

```bash
python -m meterwatch.knowledge.search_jira.tool run \
  --analysis-id run_001 \
  --search-mode exact \
  --query "METERVOLTA-5465"
```

Event code:

```bash
python -m meterwatch.knowledge.search_jira.tool run \
  --analysis-id run_001 \
  --search-mode exact \
  --query "68"
```

## Text search

```bash
python -m meterwatch.knowledge.search_jira.tool run \
  --analysis-id run_001 \
  --search-mode text \
  --query "no power failure event log record after power down" \
  --top-k 5
```

## Semantic search

```bash
python -m meterwatch.knowledge.search_jira.tool run \
  --analysis-id run_001 \
  --search-mode semantic \
  --query "clock rollback after power restoration" \
  --semantic-model-path "models/all-MiniLM-L6-v2.pt" \
  --top-k 5
```

Disable the embedding cache only for troubleshooting:

```bash
--no-semantic-cache
```

## Filters from shared memory

Filters are applied before scoring:

```bash
python -m meterwatch.knowledge.search_jira.tool run \
  --analysis-id run_001 \
  --search-mode text \
  --query "power failure event log" \
  --metadata-filter product=VOLTA \
  --metadata-filter meter_type=MX100 \
  --metadata-filter priority=High
```

Supported normalized fields include:

```text
issue_key
issue_id
summary
priority
reporter
labels / label
product
meter_type / variant
source_file
status
resolution
component
fix_version
created
updated
assignee
```

Repeated values for the same key have OR semantics. Different keys have AND
semantics.

## Output

```text
data/processed/<analysis_id>/rag/retrieval/
└── jira_search_<search_id>.json
```

Each result has a common evidence-friendly shape:

```json
{
  "rank": 1,
  "source_type": "jira",
  "ref_id": "METERVOLTA-5465",
  "issue_key": "METERVOLTA-5465",
  "summary": "...",
  "content": "...",
  "score": 0.82,
  "score_kind": "lexical_relevance",
  "higher_is_better": true,
  "matched_fields": ["summary", "body"],
  "metadata": {
    "priority": "Medium",
    "labels": [],
    "products": ["VOLTA"],
    "meter_types": ["MX100", "MX300"],
    "source_files": ["jira_past_issues.csv", "jira_past_issues_RAG_text.csv"]
  }
}
```

The report also exposes dataset statistics, duplicate merging, filter counts,
search modes executed, candidate counts and whether enough results were found.

## Security boundary

`Search_Jira` only reads local CSV files and writes a local JSON retrieval
report. The ticket-upload script, Jira API URL, credentials and HTTP POST logic
are intentionally not imported or included.
