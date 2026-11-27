# Limitations of the additional experiments

1. **Shared source prompts / possible leakage (not fixed, by instruction).** The original audit found that MAGE's continuation texts begin with the human-written prompt (96% of continuation texts in the full train file start with the same first 12 words as a human text). In the sampled data, 118 of the 4,000 test texts (2.95%) share their first 30 words with a training text, mostly AI texts from other generators on the same prompt. The train/test split was deliberately **not** changed. A sensitivity analysis excluding those 118 rows changes accuracy by less than 0.4 points for every additional experiment (`Tables/Table_D_...`), but a *grouped* evaluation (all texts derived from one source prompt kept on the same side of the split) was not done and is the most valuable future extension.
2. **One data sample, one split.** The five-seed check changes only the Random Forest seed. Bootstrap intervals describe test-set sampling only. Different training/test samples were not tried.
3. **Untuned classifiers.** XGBoost used fixed settings chosen in advance (no tuning, no early stopping); Random Forest and the linear models were also untuned. Conclusions about XGBoost depend on those settings.
4. **Ablation is conditional on the other groups.** It shows each group's contribution *given* the remaining groups. FC2 and FC3 overlap (punctuation share appears in both; lexical density is computed from POS tags in FC3), so a group with no measurable ablation effect (FC3) is not necessarily uninformative alone. Group-alone and pairwise-combination experiments were not part of this extension.
5. **Ablation was done with Random Forest only.** XGBoost was not run on FC5 without TF-IDF, so the finding that TF-IDF adds nothing is established for Random Forest only. The explanation offered in the report (random feature subsets dominated by sparse TF-IDF columns) is a hypothesis and was not tested.
6. **Multiple comparisons.** Many McNemar tests are reported without correction. Only the removal of FC1 and the XGBoost gain on FC5 are clearly robust; the XGBoost gains on FC2/FC3/FC4 (p = 0.025-0.042) are weak evidence.
7. **In-domain evaluation only.** No cross-domain or cross-generator claim is made.
8. **MAGE generators** are older LLMs; results may not transfer to newer models.
9. **Environment dependency.** XGBoost needed the OpenMP runtime (`libomp`), installed with Homebrew for this run (see `XGBoost_Results/execution_log.txt` for versions).

## Experiments not done
Grouped (prompt-level) split; XGBoost on FC5 without TF-IDF; hyper-parameter tuning; repetition over several data samples; group-alone / pairwise ablations; cross-domain evaluation. **No planned experiment failed or was skipped.**
