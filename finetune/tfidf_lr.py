"""Method 1: TF-IDF + one-vs-rest logistic regression, the cheap bar.

Trains on the 65 train policies. The regularisation strength and one global threshold are
chosen on the 15 dev policies; the 35 test policies are scored once, at the end.

    python finetune/tfidf_lr.py
"""

from __future__ import annotations

import json

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

from common import CATEGORIES, RUNS, ZIP, best_threshold, load_splits, segments, summary, to_sets

from noticetrail import opp115

C_GRID = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)


def main() -> None:
    policies = opp115.load(ZIP)
    splits = load_splits()
    train, dev, test = (segments(policies, splits[k]) for k in ("train", "dev", "test"))
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    x_train = vec.fit_transform([s.text for s in train])
    y_train = np.array([[c in s.labels for c in CATEGORIES] for s in train], dtype=int)

    def fit(c: float) -> OneVsRestClassifier:
        clf = LogisticRegression(C=c, class_weight="balanced", max_iter=5000)
        return OneVsRestClassifier(clf).fit(x_train, y_train)

    dev_gold = [s.labels for s in dev]
    x_dev = vec.transform([s.text for s in dev])
    search = []
    for c in C_GRID:
        threshold, f1 = best_threshold(dev_gold, fit(c).predict_proba(x_dev))
        search.append({"C": c, "threshold": threshold, "dev_macro_f1": round(f1, 4)})
    chosen = max(search, key=lambda r: r["dev_macro_f1"])

    model = fit(chosen["C"])
    probs = model.predict_proba(vec.transform([s.text for s in test]))
    result = {
        "method": "TF-IDF (1-2 grams) + one-vs-rest logistic regression",
        "chosen_on_dev": chosen,
        "dev_search": search,
        "test": summary([s.policy for s in test], [s.labels for s in test],
                        to_sets(probs, chosen["threshold"])),
    }
    RUNS.mkdir(exist_ok=True)
    (RUNS / "tfidf_lr.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in ("chosen_on_dev", "test")}, indent=2))


if __name__ == "__main__":
    main()
