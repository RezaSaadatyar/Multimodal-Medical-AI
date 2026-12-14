# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Train-fitted classical representations and validation-selected probes."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA, FastICA, DictionaryLearning
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from representation_contracts import classification_scores


# =========================== 01. Representation Fit ===========================
def fit_representations(x, split, seed=42):
    train = split == 'train'
    scaler = make_pipeline(SimpleImputer(strategy='median'), StandardScaler())
    xs = scaler.fit(x[train]).transform(x)
    models = {
        'pca': PCA(n_components=4),
        'ica': FastICA(
            n_components=4,
            whiten='unit-variance',
            random_state=seed,
            max_iter=1000,
        ),
        'sparse': DictionaryLearning(
            n_components=6, alpha=1, max_iter=100, random_state=seed
        ),
    }
    features = {
        'raw_imputed': scaler.named_steps['simpleimputer'].transform(x),
        'standardised': xs,
        'robust': make_pipeline(
            SimpleImputer(strategy='median'), RobustScaler()
        )
        .fit(x[train])
        .transform(x),
        'minmax': make_pipeline(
            SimpleImputer(strategy='median'), MinMaxScaler()
        )
        .fit(x[train])
        .transform(x),
    }
    for name, model in models.items():
        model.fit(xs[train])
        features[name] = model.transform(xs)
    return features, models, scaler


# ============================ 02. Matched Probes =============================
def benchmark(
    features,
    y,
    split,
    seed=42,
    *,
    groups=None,
    families=("logistic", "svm", "random_forest"),
):
    """Select each configured family on validation; report test without retuning."""
    train, val, test = (split == s for s in ('train', 'validation', 'test'))
    factories = {
        "logistic": lambda: [
            make_pipeline(
                StandardScaler(), LogisticRegression(C=c, max_iter=1000)
            )
            for c in (0.1, 1, 10)
        ],
        "svm": lambda: [
            make_pipeline(StandardScaler(), SVC(C=c)) for c in (0.1, 1, 10)
        ],
        "random_forest": lambda: [
            RandomForestClassifier(
                n_estimators=80, max_depth=depth, random_state=seed
            )
            for depth in (3, 8, None)
        ],
    }
    if not families or any(family not in factories for family in families):
        raise ValueError("Specify one or more supported probe families.")
    rows = []
    for name, x in features.items():
        for family in families:
            candidates = factories[family]()
            for model in candidates:
                model.fit(x[train], y[train])
            scores = [
                classification_scores(
                    y[val], model.predict(x[val]), classes=np.unique(y[train])
                )['macro_f1']
                for model in candidates
            ]
            best = int(np.argmax(scores))
            for role, mask in [('validation', val), ('test', test)]:
                rows.append(
                    {
                        'representation': name,
                        'model': family,
                        'partition': role,
                        'selected_candidate': best,
                        'selected_parameters': str(
                            candidates[best].get_params(deep=False)
                        ),
                        **classification_scores(
                            y[mask],
                            candidates[best].predict(x[mask]),
                            (
                                None
                                if groups is None
                                else np.asarray(groups)[mask]
                            ),
                            classes=np.unique(y[train]),
                        ),
                    }
                )
    return pd.DataFrame(rows)


# ==================== 03. Projection Perturbation Analysis ====================
def projection_robustness(x, y, groups, split, scaler, pca, seed=52):
    """Fixed train-only PCA/probe under artificial held-out perturbations."""
    train, val, test = (split == s for s in ('train', 'validation', 'test'))
    z = pca.transform(scaler.transform(x))
    models = [
        make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=1000))
        for c in (0.1, 1, 10)
    ]
    for model in models:
        model.fit(z[train], y[train])
    model = max(
        models,
        key=lambda m: classification_scores(y[val], m.predict(z[val]))[
            'macro_f1'
        ],
    )
    rng = np.random.default_rng(seed)
    scale = scaler.named_steps['standardscaler'].scale_
    original = x[test]
    noisy = original + rng.normal(0, 0.5, original.shape) * scale
    missing = original.copy()
    missing[rng.random(original.shape) < 0.15] = np.nan
    rows = []
    for name, perturbed in [
        ('clean', original),
        ('noise_0.5_train_sd', noisy),
        ('missing_15_percent', missing),
    ]:
        encoded = pca.transform(scaler.transform(perturbed))
        reconstructed = scaler.named_steps['standardscaler'].inverse_transform(
            pca.inverse_transform(encoded)
        )
        rows.append(
            {
                'condition': name,
                'mse_to_clean_reference': float(
                    np.mean((original - reconstructed) ** 2)
                ),
                **classification_scores(
                    y[test], model.predict(encoded), groups[test]
                ),
            }
        )
    return pd.DataFrame(rows)
