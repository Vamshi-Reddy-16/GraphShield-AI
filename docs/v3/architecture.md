# GraphShield-AI v3 architecture

GraphShield-AI v3 extends the verified v2 local-first platform with a
provenance-aware research knowledge graph, deterministic hybrid retrieval,
and bounded graph research experiments.

```mermaid
flowchart LR
  D[Permitted docs and synthetic fixtures] --> K[Knowledge graph]
  D --> L[Lexical index]
  K --> R[Bounded graph retrieval]
  L --> R
  R --> A[Evidence-grounded Graph RAG]
  A --> C[Case and analyst workflow]
  G[Transaction graph] --> S[Serving GNNs]
  S --> C
```

The public demo indexes project documentation and synthetic registry facts
only. Restricted Elliptic data remains outside public artifacts and external
providers. The retrieval engine is deterministic TF-IDF plus bounded
NetworkX traversal; it is not presented as a general-purpose LLM.

## Architecture decisions

- **Knowledge graph:** NetworkX fallback with typed nodes, provenance and
  access classification; Neo4j remains the optional service-backed graph.
- **Retrieval:** lexical retrieval is the reproducible baseline. Graph
  context is joined only through fixed, bounded relationships.
- **Agents:** deterministic tool orchestration remains the default. Tools
  have explicit size and authorization boundaries.
- **Experiments:** synthetic heterogeneous and link-prediction results are
  reported separately from AMLSim and Elliptic results.
- **Cloud:** deployment manifests are architecture only; no paid resources
  are provisioned by this project.
