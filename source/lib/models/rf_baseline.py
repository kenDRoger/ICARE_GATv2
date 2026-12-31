import numpy as np
from sklearn.ensemble import RandomForestClassifier


def _oversample_indices(y, rng):
    y = np.asarray(y, dtype=np.int64)
    classes, counts = np.unique(y, return_counts=True)
    target = int(counts.max())
    parts = []
    for cls in classes:
        idx = np.flatnonzero(y == cls)
        if idx.size < target:
            extra = rng.choice(idx, size=target - idx.size, replace=True)
            idx = np.concatenate([idx, extra])
        parts.append(idx)
    combined = np.concatenate(parts)
    rng.shuffle(combined)
    return combined


class RfBaseline:

    def __init__(self, n_estimators=300, max_depth=None, min_samples_leaf=1,
                 class_weight=None, weighted_sampling=True,
                 random_state=42, n_jobs=-1):
        self.weighted_sampling = weighted_sampling
        self.random_state = random_state
        self.clf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            class_weight=class_weight,
            random_state=random_state,
            n_jobs=n_jobs,
        )

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.int64)
        if self.weighted_sampling:
            rng = np.random.default_rng(self.random_state)
            idx = _oversample_indices(y, rng)
            X, y = X[idx], y[idx]
        self.clf.fit(X, y)
        return self

    def predict_proba(self, X):
        return self.clf.predict_proba(np.asarray(X, dtype=np.float32))[:, 1]
