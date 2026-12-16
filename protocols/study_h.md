# Study H protocol: language models as rerankers, and a test for memorised edits

Fixed before any model output was obtained. Two questions: (1) do language models, asked to reorder the tuned ranker's
suggestions, find correct parents more often on edits made after their training data were collected; (2) do they do
better on edits that were public before their training data were collected, which would mean that temporal evaluations
of language models are inflated by memorised releases.

## Models and inference

| Model (API identifier) | Published cutoff |
|---|---|
| Claude Haiku 4.5 (`claude-haiku-4-5-20251001`) | training data July 2025 (reliable knowledge February 2025) |
| Claude Opus 4.6 (`claude-opus-4-6`) | training data August 2025 (reliable knowledge May 2025) |
| Claude Haiku 5.5 (`claude-haiku-5-5`) | knowledge June 2026 |

- No extended thinking (Haiku 5.5: thinking disabled), temperature 0 (Haiku 5.5: the API accepts no temperature for this
  model, which the pilot showed; its default sampling is used), at most 64 output tokens, one request per query
  and model, sent through the Message Batches API. A pilot of 20 queries per model, sent before the batches, checks the
  requests, the answer format and the cost; its answers are not used. Total spending is capped at 30 USD.

## Queries and candidates

- Candidates: the tuned ranker's top 20 (Study D lists, GBR_del_c, std folds), presented in the ranker's order, by label
  (identifiers only where two candidates share a label). Prompts (`code/study_h/prepare_llm.py`): the ontology's title,
  the class label (for a new class, its label at first appearance), for re-parenting its current parents, and the
  numbered candidates; the model is asked for the numbers of the 10 most likely parents, best first.
- Horizon bins and when their edits were made: 2019 cutoff, 1y and 2y (July 2019 – July 2021); 2021 cutoff, 1y and 2y
  (July 2021 – July 2023); 2023 cutoff, 1y (July 2023 – July 2024), 2y (July 2024 – July 2025) and 3y+ (July 2025 –
  November 2026). Edits of the 2023 1y bin and earlier were public before every model's cutoff; edits of the 2023 3y+
  bin were made after the training data of Haiku 4.5 and Opus 4.6 were collected, and mostly before Haiku 5.5's cutoff.
- Every query of the 2023 1y and 3y+ bins (the memorisation test); in the other bins at most 30 queries per cutoff,
  ontology, task and bin (fixed seed). Queries with no correct class at all are left out of every measure, as in Study D.

## Measures

- A model's order: the numbers it returns (valid, first occurrence), then the remaining candidates in the ranker's order.
  An answer with no valid number keeps the ranker's order; the share of such answers is reported.
- Per query: reciprocal rank of the first correct class within the 20 (0 if none; correct as in Study D), Hits@1,
  Hits@5. Gain = model order minus ranker order, same query.

## Analyses (per task: re-parenting, new classes; per ontology, ontologies with at least 10 queries; ontology bootstrap
## with 4,000 resamples)

1. Gain on edits made after the training data of Haiku 4.5 and Opus 4.6 (2023 cutoff, 3y+ bin), for each model.
2. Memorisation test (primary; ontologies with at least 5 queries in each of the two bins): at the 2023 cutoff, (Haiku 5.5 gain − Haiku 4.5 gain) on the 3y+ bin minus the same
   difference on the 1y bin. Both models answer the same queries, so differences in ability and in difficulty between
   the bins cancel; what remains is how much more Haiku 5.5 gains on edits that only it could have seen. Memorisation is
   indicated if this is positive and its interval excludes zero. Secondary: each model's gain on the 3y+ bin minus its
   gain on the 1y bin.
3. Context: each model's and the ranker's reciprocal rank per bin.
