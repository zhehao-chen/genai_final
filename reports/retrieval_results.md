# Retrieval results: plain BGE RAG (B) vs classifier-guided BGE RAG (C)

Same BGE model, FAISS index and query; C adds alpha * P(direction) with alpha = 0.3 (chosen on validation) when the top class probability is >= 0.5.

| Set | Subset | n | B hit@3 | C hit@3 | B hit@1 | C hit@1 | B MRR | C MRR |
|---|---|---|---|---|---|---|---|---|
| test | definite label | 31 | 0.81 | **0.94** | 0.42 | 0.52 | 0.62 | 0.72 |
| test | insufficient (GEN-01) | 29 | 0.66 | **1.00** | 0.31 | 1.00 | 0.52 | 1.00 |
| test | definite, classifier wrong | 11 | 0.91 | **0.82** | 0.36 | 0.00 | 0.61 | 0.42 |
| handwritten | definite label | 18 | 0.94 | **1.00** | 0.67 | 0.72 | 0.82 | 0.86 |
| handwritten | insufficient (GEN-01) | 6 | 0.67 | **1.00** | 0.00 | 1.00 | 0.35 | 1.00 |
| handwritten | definite, classifier wrong | 3 | 1.00 | **1.00** | 0.67 | 0.33 | 0.83 | 0.67 |
