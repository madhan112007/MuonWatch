"""Phase 4: anomaly detectors. Each has fit(X) and score(X)."""
import warnings
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


class MaxPullDetector:
    """Baseline: largest absolute pull per block."""

    def fit(self, X: np.ndarray):
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return np.max(np.abs(X), axis=1)


class IsolationForestDetector:
    def __init__(self, cfg: dict, seed: int = 0):
        # Bug fix: accept seed so each evaluation seed uses a different forest.
        self._cfg  = cfg
        self._seed = seed
        self._clf  = IsolationForest(
            n_estimators=cfg["isolation_forest"]["n_estimators"],
            random_state=seed,
        )

    def fit(self, X: np.ndarray):
        self._clf.fit(X)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        # score_samples returns higher values for NORMAL points; negate so
        # higher score = more anomalous (spec section 8).
        return -self._clf.score_samples(X)


class AutoencoderDetector:
    def __init__(self, cfg: dict, seed: int = 0):
        hidden = cfg["autoencoder"]["hidden"]
        self._scaler = StandardScaler()
        # Bug fix: remove early_stopping so the full training set is used.
        # Raise max_iter (config: 2000) so it has enough iterations to converge.
        self._ae = MLPRegressor(
            hidden_layer_sizes=tuple(hidden),
            max_iter=cfg["autoencoder"]["max_iter"],
            random_state=seed,
        )

    def fit(self, X: np.ndarray):
        Xs = self._scaler.fit_transform(X)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self._ae.fit(Xs, Xs)
        for w in caught:
            if "ConvergenceWarning" in str(w.category):
                print(f"[autoencoder] ConvergenceWarning after {self._ae.max_iter} iterations "
                      "(reported per spec §8)")
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        Xs    = self._scaler.transform(X)
        recon = self._ae.predict(Xs)
        return np.mean((Xs - recon) ** 2, axis=1)
