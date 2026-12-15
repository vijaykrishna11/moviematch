# Exact and approximate search over 28,572 two-tower movie vectors

Top 100, 2,000 users, one query at a time on one thread.

| index | share of the exact top found | p50 | p95 | build |
|---|---|---|---|---|
| FAISS flat (exact) | 1.0000 | 0.744 ms | 1.370 ms | 0.0 s |
| FAISS IVF, 256 lists, 4 probed | 0.6569 | 0.069 ms | 0.138 ms | 0.4 s |
| FAISS IVF, 256 lists, 16 probed | 0.9078 | 0.099 ms | 0.184 ms | 0.4 s |
| FAISS IVF, 256 lists, 64 probed | 0.9888 | 0.183 ms | 0.319 ms | 0.4 s |
| FAISS HNSW, M 32, efSearch 128 | 0.9816 | 0.249 ms | 0.377 ms | 12.1 s |
| FAISS HNSW, M 32, efSearch 512 | 0.9992 | 0.867 ms | 1.245 ms | 10.5 s |
| FAISS HNSW, M 32, efSearch 1024 | 0.9999 | 2.338 ms | 3.604 ms | 10.8 s |
