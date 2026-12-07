import re

import numpy as np

TOKEN = re.compile(r"[A-Za-z_][A-Za-z_0-9]*|\d+|==|!=|<=|>=|->|&&|\|\||[^\sA-Za-z_0-9]")


def train_predict(cfg, train_items, test_texts):
    """Bag-of-tokens logistic regression on the clean training texts (or clean + augmented copies).
    train_items: list of (text, label). test_texts: {cond: list[str]}. Returns {cond: (pred, score)}."""
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.linear_model import LogisticRegression
    b = cfg["bow"]
    vec = CountVectorizer(tokenizer=TOKEN.findall, token_pattern=None, lowercase=False, min_df=b["min_df"],
                          max_features=b["max_features"])
    X = vec.fit_transform([t for t, _ in train_items])
    y = np.array([l for _, l in train_items])
    clf = LogisticRegression(C=b["C"], max_iter=b["max_iter"], class_weight="balanced", solver="lbfgs")
    clf.fit(X, y)
    out = {}
    for cond, texts in test_texts.items():
        s = clf.decision_function(vec.transform(texts))
        out[cond] = ((s > 0).astype(int), s)
    return out
