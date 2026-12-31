# Where such a model fits in a recommender

The tests on this dataset are in the README, section "Check against a full recommender". This page is about larger systems. The recommendations follow from the experiments here and from published reports; they were not tested at that scale.

**What carries over to a larger system** is the way of deciding, not the size of the gains:

| | Model supplies candidates to a ranker | Model writes the final list |
|---|---|---|
| Main metric | hit@K at the K that is really retrieved | NDCG@10 |
| Must not get worse | rare items; final metric after the ranker | large-K recall, if other stages use it |
| Post-training that moves that metric here | S-DPO with random negatives | GRPO, with the anchor if recall matters |
| Fair control | the same extra quota for the existing retrieval model | small traffic, total cost included |

Published systems show both settings. [PLUM](https://arxiv.org/abs/2510.07784) at YouTube was tested as an addition to the candidate pool against a baseline whose best retrieval model got the same extra quota, and still improved engagement, on a corpus of billions of videos. [OneRec](https://arxiv.org/abs/2506.13695) at Kuaishou replaces the cascade; its app stay time gain in the A/B test was 0.01% from generation alone and 0.54% with selection by a reward model, so a scoring step stays useful there too.
