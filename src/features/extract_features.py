"""Step 3-4: extract interpretable per-document features (no fitting involved; each text is
processed independently, so no information flows between train and test).

Feature groups
  FC1  lexical_stylometric : lexical richness / vocabulary diversity / other stylometric measures
  FC2  sentence_punct      : sentence length, word length, punctuation frequency
  FC3  readability_pos     : readability indices, POS proportions, simple syntactic statistics
"""
from collections import Counter
import math
from pathlib import Path
import string
import sys

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import spacy
from spacy.lang.en.stop_words import STOP_WORDS
import textstat

from src.config import (
    FEATURE_GROUPS_FILE,
    ensure_output_dirs,
    features_split_file,
    sampled_split_file,
)

UPOS = [
    "ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN", "NUM", "PART",
    "PRON", "PROPN", "PUNCT", "SCONJ", "SYM", "VERB", "X",
]
PUNCT_MARKS = {
    ",": "comma", ".": "period", ";": "semicolon", ":": "colon", "!": "exclamation",
    "?": "question", "-": "hyphen", "'": "apostrophe", '"': "double_quote",
    "(": "open_paren", ")": "close_paren",
}
MATTR_WINDOW = 50


def mattr(words, w=MATTR_WINDOW):
    """Compute Moving-Average Type-Token Ratio (MATTR) over a sliding window of size w."""
    n = len(words)
    if n <= w:
        return len(set(words)) / n
    c = Counter(words[:w])
    tot = len(c) / w
    k = 1
    for i in range(w, n):
        out = words[i - w]
        c[out] -= 1
        if c[out] == 0:
            del c[out]
        c[words[i]] += 1
        tot += len(c) / w
        k += 1
    return tot / k


def lexical_features(words):
    """Compute vocabulary richness and lexical distribution features for a sequence of lowercased words."""
    n = len(words)
    cnt = Counter(words)
    v = len(cnt)
    freq_of_freq = Counter(cnt.values())
    yule_k = 1e4 * (sum(i * i * m for i, m in freq_of_freq.items()) - n) / (n * n)
    p = np.array(list(cnt.values())) / n
    return {
        "ttr": v / n,
        "root_ttr_guiraud": v / math.sqrt(n),
        "log_ttr_herdan": math.log(v) / math.log(n) if n > 1 else 0.0,
        "mattr_50": mattr(words),
        "yule_k": yule_k,
        "hapax_ratio": freq_of_freq.get(1, 0) / n,
        "dis_legomena_ratio": freq_of_freq.get(2, 0) / n,
        "hapax_type_ratio": freq_of_freq.get(1, 0) / v,
        "word_entropy": float(-(p * np.log2(p)).sum()),
        "stopword_ratio": sum(w in STOP_WORDS for w in words) / n,
        "long_word_ratio": sum(len(w) > 6 for w in words) / n,
    }


def doc_features(doc, text):
    """Extract all 63 dense features (FC1, FC2, FC3) from a single spaCy Doc and raw cleaned text."""
    toks = [t for t in doc if not t.is_space]
    alpha = [t for t in toks if t.is_alpha]
    words = [t.text.lower() for t in alpha]
    n = len(words)
    f = {}
    # ---- FC1 ----
    f.update(lexical_features(words))
    nchar = max(len(text), 1)
    f["capitalised_word_ratio"] = sum(t.text[0].isupper() for t in alpha) / n
    f["digit_char_ratio"] = sum(c.isdigit() for c in text) / nchar
    f["uppercase_char_ratio"] = sum(c.isupper() for c in text) / nchar
    # ---- FC2 ----
    sents = [[t for t in s if not t.is_space] for s in doc.sents]
    sl = np.array([sum(t.is_alpha for t in s) for s in sents if len(s)], dtype=float)
    sl = sl if len(sl) else np.array([float(n)])
    f["avg_sentence_len"] = sl.mean()
    f["std_sentence_len"] = sl.std()
    f["cv_sentence_len"] = sl.std() / sl.mean() if sl.mean() else 0.0
    f["median_sentence_len"] = float(np.median(sl))
    f["max_sentence_len"] = sl.max()
    f["long_sentence_ratio"] = float((sl > 25).mean())
    f["short_sentence_ratio"] = float((sl < 8).mean())
    wl = np.array([len(w) for w in words], dtype=float)
    f["avg_word_len"] = wl.mean()
    f["std_word_len"] = wl.std()
    for ch, name in PUNCT_MARKS.items():
        f[f"punct_{name}_per_word"] = text.count(ch) / n
    f["punct_total_per_word"] = sum(c in string.punctuation for c in text) / n
    f["commas_per_sentence"] = text.count(",") / len(sents) if sents else 0.0
    # ---- FC3 ----
    f["flesch_reading_ease"] = textstat.flesch_reading_ease(text)
    f["flesch_kincaid_grade"] = textstat.flesch_kincaid_grade(text)
    f["gunning_fog"] = textstat.gunning_fog(text)
    f["smog_index"] = textstat.smog_index(text)
    f["automated_readability_index"] = textstat.automated_readability_index(text)
    f["coleman_liau_index"] = textstat.coleman_liau_index(text)
    f["dale_chall"] = textstat.dale_chall_readability_score(text)
    f["syllables_per_word"] = textstat.syllable_count(text) / n
    pos = Counter(t.pos_ for t in toks)
    nt = max(len(toks), 1)
    for p in UPOS:
        f[f"pos_{p.lower()}"] = pos.get(p, 0) / nt
    nonpunct = max(nt - pos.get("PUNCT", 0), 1)
    f["lexical_density"] = sum(pos.get(p, 0) for p in ("NOUN", "PROPN", "VERB", "ADJ", "ADV")) / nonpunct
    dd = [abs(t.i - t.head.i) for t in toks if t.dep_ != "ROOT"]
    f["mean_dependency_distance"] = float(np.mean(dd)) if dd else 0.0
    return f


GROUPS = {}


def build_groups(columns):
    """Partition extracted feature columns into FC1, FC2, and FC3 lists."""
    fc1 = [c for c in columns if c in {
        "ttr", "root_ttr_guiraud", "log_ttr_herdan", "mattr_50", "yule_k", "hapax_ratio",
        "dis_legomena_ratio", "hapax_type_ratio", "word_entropy", "stopword_ratio",
        "long_word_ratio", "capitalised_word_ratio", "digit_char_ratio", "uppercase_char_ratio",
    }]
    fc2 = [c for c in columns if c in {
        "avg_sentence_len", "std_sentence_len", "cv_sentence_len", "median_sentence_len",
        "max_sentence_len", "long_sentence_ratio", "short_sentence_ratio", "avg_word_len",
        "std_word_len", "punct_total_per_word", "commas_per_sentence",
    } or c.startswith("punct_")]
    fc3 = [c for c in columns if c not in fc1 and c not in fc2]
    return fc1, fc2, fc3


def run(split: str):
    """Extract features for a sampled split and save the resulting DataFrame as a pickle file."""
    df = pd.read_csv(sampled_split_file(split))
    nlp = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])
    rows = []
    for i, doc in enumerate(nlp.pipe(df.text.tolist(), batch_size=64, n_process=4)):
        rows.append(doc_features(doc, df.text.iat[i]))
        if i % 2000 == 0:
            print(split, i, flush=True)
    feats = pd.DataFrame(rows)
    out = pd.concat([df.reset_index(drop=True), feats], axis=1)
    out.to_pickle(features_split_file(split))
    return feats.columns.tolist()


def main() -> None:
    """Extract features for train and test splits and save feature-group metadata."""
    ensure_output_dirs()
    cols = None
    for s in ("train", "test"):
        cols = run(s)
    fc1, fc2, fc3 = build_groups(cols)
    pd.Series({"FC1": fc1, "FC2": fc2, "FC3": fc3}).to_json(FEATURE_GROUPS_FILE, indent=2)
    print({k: len(v) for k, v in zip(("FC1", "FC2", "FC3"), (fc1, fc2, fc3))})


if __name__ == "__main__":
    main()
