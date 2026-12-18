"""Phase 6: a simulated online experiment (A/B test) built on the offline evaluation.

MovieMatch has had no live traffic, so nothing here is a measured user response. The module
asks a narrower question that the offline data can answer: if the ranker were tested against the
current order on the people in the validation window, under a stated click model, how many users
would the test need, would it find the gain the offline NDCG shows, and would stopping early when
the result looks good break the error rate the test promises?
"""
