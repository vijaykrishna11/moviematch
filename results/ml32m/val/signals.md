# Phase 5 retrievers as sources and as ranker signals, window `val`

## As a source: recall added by 100 more movies outside the union (warm users)

| retriever | recall added |
|---|---|
| popularity_decay_90d | 0.0261 [0.0241, 0.0280] |
| tag_content | 0.0136 [0.0121, 0.0150] |
| two_tower | 0.0463 [0.0437, 0.0486] |

## As a ranker feature, cohort `warm` (5817 users)

| added signal | ndcg@10 | change in ndcg@10 | recall@10 | hitrate@10 | recall@50 |
|---|---|---|---|---|---|
| none (Phase 3 ranker) | 0.1349 [0.1304, 0.1400] | +0.0000 [+0.0000, +0.0000] | 0.0824 | 0.5099 | 0.2186 |
| tag_content | 0.1346 [0.1305, 0.1399] | -0.0004 [-0.0024, +0.0016] | 0.0836 | 0.5192 | 0.2209 |
| two_tower | 0.1382 [0.1333, 0.1429] | +0.0032 [+0.0012, +0.0053] | 0.0829 | 0.5161 | 0.2201 |
| tag_content+two_tower | 0.1386 [0.1342, 0.1437] | +0.0037 [+0.0016, +0.0057] | 0.0849 | 0.5192 | 0.2232 |

## As a ranker feature, cohort `new_user` (3951 users)

| added signal | ndcg@10 | change in ndcg@10 | recall@10 | hitrate@10 | recall@50 |
|---|---|---|---|---|---|
| none (Phase 3 ranker) | 0.4264 [0.4170, 0.4347] | +0.0000 [+0.0000, +0.0000] | 0.0843 | 0.8836 | 0.2445 |
| tag_content | 0.4257 [0.4163, 0.4340] | -0.0007 [-0.0016, +0.0001] | 0.0843 | 0.8836 | 0.2441 |
| two_tower | 0.4258 [0.4163, 0.4342] | -0.0006 [-0.0012, +0.0000] | 0.0843 | 0.8836 | 0.2440 |
| tag_content+two_tower | 0.4258 [0.4163, 0.4342] | -0.0006 [-0.0012, +0.0000] | 0.0843 | 0.8836 | 0.2465 |
