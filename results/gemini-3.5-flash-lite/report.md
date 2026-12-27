# Evaluation report

Model: gemini-3.5-flash-lite  
Cases completed by both versions: 20 of 20

- v1: BM25 search, one attempt
- v2: hybrid search with reranking, up to three attempts

| Metric | v1 | v2 | Change |
|---|---:|---:|---:|
| Task success | 0.850 | 0.950 | +0.100 |
| Retrieval recall@3 | 0.868 | 1.000 | +0.132 |
| Selection recall | 0.868 | 0.974 | +0.105 |
| Grounded bullets | 1.000 | 1.000 | +0.000 |
| Model-graded quality (1-5) | 4.204 | 4.093 | -0.111 |
| Average attempts | 0.950 | 1.000 | +0.050 |

Quality covers the 18 cases graded for both versions.

## Cases with a failure

- `leadership_001` (v1): RETRIEVAL, SELECTION
- `synonym_001` (v1): RETRIEVAL, SELECTION, HALTED
- `abbrev_001` (v1): RETRIEVAL, SELECTION
- `leadership_001` (v2): SELECTION

Totals: v1 HALTED 1; v1 RETRIEVAL 3; v1 SELECTION 3; v2 SELECTION 1
