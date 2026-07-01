## 2026-07-01 - [Pre-computing tokens and regex in SemanticRouter]
**Learning:** Redundant tokenization and regex execution in a loop (for every agent on every request) is a major CPU bottleneck in lexical routing. Pre-tokenizing static metadata and pre-compiling regexes can yield a 5x performance improvement.
**Action:** Always look for static data that is being re-processed on every request, especially in routers or evaluators that iterate over a registry of agents/capabilities.
