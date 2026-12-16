# Study G protocol: a learned switch between the reasoner and the learned ranker

Fixed before the switch was applied to any test query. Study C showed that a per-query choice between the reasoner
ranker and the history-trained ranker, made with knowledge of the target's entailment status (the oracle), would gain
0.09–0.15 MRR, and that no fixed rule captures this. Study G asks whether that choice can be learned from information
available at the cutoff.

## Question and criterion

- Can a classifier trained on the training ontologies' past edits predict, from the cutoff release alone, whether a
  class's next parent is already entailed, well enough that choosing per query between the reasoner ranker (R0) and the
  history-trained ranker (L0) beats both on re-parenting?
- Criterion (the H6 criterion of Study C, applied to the switch), at each cutoff: (1) on all re-parenting edits the switch
  beats both R0 and L0 (both ontology-bootstrap intervals exclude 0); (2) on non-entailed edits the lower interval bound of
  switch − L0 is above −0.01 MRR. Supported if both hold at both cutoffs.

## Design

- Scope: re-parenting, cutoffs 2021 and 2023, std folds; the Study C test queries and the component ranks already
  computed (R0 from Study A, L0 from Study C). The switch takes, per query, the rank of one component; no new ranking is
  computed.
- Training examples, per fold: the own-namespace existing-class edits in the history windows (r1 → cutoff) of the fold's
  training ontologies. Label: whether the new parent was entailed by the r1 snapshot (HermiT, as in the X regime).
  Features are computed on the r1 snapshot (graph and HermiT hierarchy). Edits whose class has no HermiT entry at r1 are
  dropped. Test queries: features on the cutoff snapshot. No test ontology contributes training examples, and no
  information dated after the cutoff is used.
- Features of a class x in its snapshot:
  1. number of asserted parents;
  2. number of direct inferred superclasses (HermiT);
  3. direct inferred superclasses that are not asserted parents;
  4. asserted parents that are not direct inferred superclasses;
  5. inferred ancestors minus asserted ancestors (transitive closures);
  6. number of asserted children;
  7. relation links from x; 8. relation links to x;
  9. depth (shortest asserted path to a root);
  10. words in the label;
  11. share of the ontology's classes with feature 3 > 0;
  12. relation links per class in the ontology;
  13. log number of classes in the ontology.
- Classifier: LightGBM binary, 200 trees, learning rate 0.05, 15 leaves, at least 20 examples per leaf, seed 0; each
  training ontology's examples weighted to equal total weight. No tuning.
- Rule (primary): R0's rank if the predicted probability of an entailed next parent is at least 0.5, otherwise L0's.
  Secondary rule, reported alongside: threshold 0.3.

## Reporting

- Switch against R0, L0, S1 (reasoner first) and the oracle: per-ontology MRR, ontologies with at least 10 queries,
  ontology bootstrap (4,000 resamples) and the cluster bootstrap of Study C; all, entailed and non-entailed edits;
  Hits@1 and Hits@10.
- How well the classifier predicts entailment of the test target: AUC pooled per cutoff and mean per-ontology AUC
  (ontologies with both labels); share of queries sent to the reasoner.
- Anything done differently from this protocol is reported as a deviation.
