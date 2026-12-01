# Architecture — Knowledge Agent v3.1.1

## Invariants

### Exact Jira terminal

```text
exact_issue_lookup_only = true
exact Search_Jira result_count = 0
→ no zero-result rescue
→ no missing-source rescue
→ exact_issue = not_found
→ next_action = report_not_found
```

### Similarité avec ticket source

```text
iteration N
→ Search_Jira exact(source_key) uniquement
→ extraction des symptômes depuis content, pas expanded_content

iteration N+1
→ requête Jira construite depuis la signature structurée
→ source_key exclu
→ validation d’au moins 2 dimensions centrales
```

## SemanticMemory v1.1.1

```python
{
    "request_analysis": {
        "exact_issue_lookup_only": False,
        "allow_semantic_broadening": True,
    },
    "symptoms": [],
    "symptom_signature": {
        "domains": [],
        "targets": [],
        "logs": [],
        "outcomes": [],
        "contexts": [],
        "qualifiers": [],
    },
    "accepted_evidence_refs": [],
    "rejected_evidence_refs": [],
    "subgoals": [],
}
```

## Validation d’un incident similaire

```text
score >= similar_incident_min_similarity
AND core_dimensions >= similar_incident_min_core_dimensions
AND candidate issue != source issue
```

Dimensions centrales :

```text
target
log
outcome
```

Le produit et le type de compteur ne sont que des bonus de cohérence.
