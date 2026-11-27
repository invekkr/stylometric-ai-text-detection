# Feature Configurations (`FC1`–`FC5`)

This project defines four base feature groups (`FC1`–`FC4`) and one combined configuration (`FC5`). Exact column lists for the 63 dense features are stored in [`data/metadata/feature_groups.json`](../data/metadata/feature_groups.json).

---

## Summary Table

| Configuration | Name | Feature Count | Source / Extractor | Scaling Applied |
|---|---|---:|---|---|
| **FC1** | Lexical & stylometric | 14 | `extract_features.py` | StandardScaler (LR, SVM); None (RF) |
| **FC2** | Sentence length & punctuation | 22 | `extract_features.py` | StandardScaler (LR, SVM); None (RF) |
| **FC3** | Readability & POS | 27 | `extract_features.py` | StandardScaler (LR, SVM); None (RF) |
| **FC4** | TF-IDF | 10,000 | `TfidfVectorizer` (train only) | L2 row normalization (built into TF-IDF) |
| **FC5** | Combined (`FC1+FC2+FC3+FC4`) | 10,063 | `ColumnTransformer` | Scaled/raw dense + sparse TF-IDF |

---

## FC1 — Lexical & Stylometric Features (14)

Computed on lowercased alphabetic tokens (`t.is_alpha`) and raw cleaned characters:
1. `ttr`: Type-Token Ratio (`V / N`)
2. `root_ttr_guiraud`: Guiraud's Root TTR (`V / sqrt(N)`)
3. `log_ttr_herdan`: Herdan's Log TTR (`log(V) / log(N)`)
4. `mattr_50`: Moving-Average Type-Token Ratio (50-word sliding window)
5. `yule_k`: Yule's characteristic *K* (`10^4 * (sum(i^2 * V_i) - N) / N^2`)
6. `hapax_ratio`: Proportion of tokens occurring once (`V_1 / N`)
7. `dis_legomena_ratio`: Proportion of tokens occurring twice (`V_2 / N`)
8. `hapax_type_ratio`: Proportion of vocabulary types occurring once (`V_1 / V`)
9. `word_entropy`: Shannon entropy of word distribution (`-sum(p * log2(p))`)
10. `stopword_ratio`: Share of words in spaCy's English stop-word list
11. `long_word_ratio`: Share of words with `len(w) > 6`
12. `capitalised_word_ratio`: Share of alphabetic tokens starting with an uppercase letter
13. `digit_char_ratio`: Share of characters that are digits
14. `uppercase_char_ratio`: Share of characters that are uppercase

## FC2 — Sentence Length & Punctuation Features (22)

Computed from `spaCy` sentence segmentation (`doc.sents`), alphabetic token lengths, and character counts:
- **Sentence length (7):** `avg_sentence_len`, `std_sentence_len`, `cv_sentence_len`, `median_sentence_len`, `max_sentence_len`, `long_sentence_ratio` (`> 25` words), `short_sentence_ratio` (`< 8` words)
- **Word length (2):** `avg_word_len`, `std_word_len`
- **Specific punctuation per word (11):** `punct_comma_per_word`, `punct_period_per_word`, `punct_semicolon_per_word`, `punct_colon_per_word`, `punct_exclamation_per_word`, `punct_question_per_word`, `punct_hyphen_per_word`, `punct_apostrophe_per_word`, `punct_double_quote_per_word`, `punct_open_paren_per_word`, `punct_close_paren_per_word`
- **Aggregate punctuation (2):** `punct_total_per_word`, `commas_per_sentence`

## FC3 — Readability & Part-of-Speech Features (27)

Computed with `textstat` and `spaCy` tagger/parser:
- **Readability & syllables (8):** `flesch_reading_ease`, `flesch_kincaid_grade`, `gunning_fog`, `smog_index`, `automated_readability_index`, `coleman_liau_index`, `dale_chall`, `syllables_per_word`
- **Universal POS proportions (17):** `pos_adj`, `pos_adp`, `pos_adv`, `pos_aux`, `pos_cconj`, `pos_det`, `pos_intj`, `pos_noun`, `pos_num`, `pos_part`, `pos_pron`, `pos_propn`, `pos_punct`, `pos_sconj`, `pos_sym`, `pos_verb`, `pos_x`
- **Syntactic & lexical density (2):**
  - `lexical_density`: `(NOUN + PROPN + VERB + ADJ + ADV) / (total_tokens - PUNCT)`
  - `mean_dependency_distance`: Mean `|token.i - token.head.i|` over non-ROOT tokens

> **Overlap note:** `pos_punct` overlaps conceptually with FC2 punctuation frequencies, and `lexical_density` is derived from POS counts in FC3.

## FC4 — TF-IDF Features (10,000)

`TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=5, max_features=10000, sublinear_tf=True)` fitted strictly on the 12,000 training texts inside each experiment's `Pipeline`.

## FC5 — Combined Features (10,063)

Horizontal concatenation via `ColumnTransformer` of all 63 dense features (`FC1` + `FC2` + `FC3`) and the 10,000 `FC4` TF-IDF features.
