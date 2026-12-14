# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Synthetic modality-specific reference tasks; not clinical measurements."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy import signal, ndimage
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline

from representation_contracts import classification_scores


# =========================== 01. Visual Phantoms =============================
def visual_data(n=180, seed=43):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:32, :32]
    y = np.arange(n) % 2
    masks = []
    for target in y:
        cx, cy = rng.uniform(13, 19, 2)
        radius = rng.uniform(5, 9)
        masks.append(
            ((xx - cx) / radius) ** 2
            + ((yy - cy) / (radius * (1 if target == 0 else 0.55))) ** 2
            <= 1
        )
    masks = np.array(masks)
    x = masks.astype(np.float32) + rng.normal(0, 0.18, masks.shape).astype(
        np.float32
    )
    return (
        x[:, None],
        masks,
        y,
        np.array([f'phantom-{i:04d}' for i in range(n)]),
    )


def physical_area(mask, spacing_mm):
    spacing = np.asarray(spacing_mm, dtype=float)
    if (
        mask.dtype != bool
        or mask.ndim != 2
        or spacing.shape != (2,)
        or not np.isfinite(spacing).all()
        or (spacing <= 0).any()
    ):
        raise ValueError('Two positive finite physical spacings are required.')
    return np.count_nonzero(mask) * np.prod(spacing)


def visual_descriptors(x, masks):
    """Pixel-domain intensity and known synthetic mask descriptors."""
    rows = []
    for image, mask in zip(x[:, 0], masks):
        if not mask.any():
            raise ValueError('Empty region of interest.')
        values = image[mask]
        coords = np.argwhere(mask)
        eigen = np.linalg.eigvalsh(np.cov(coords.T))
        perimeter = np.count_nonzero(mask & ~ndimage.binary_erosion(mask))
        rows.append(
            [
                values.mean(),
                values.std(),
                *np.quantile(values, [0.25, 0.75]),
                mask.sum(),
                perimeter,
                eigen[0] / max(eigen[1], 1e-8),
            ]
        )
    return np.array(rows, dtype=np.float32)


# ============================ 02. Clinical Text ==============================
def text_data(n_groups=60, seed=44):
    """Fictional context phrases; entire template families define the split.

    Target is current affirmation, not disease presence. Uncertain, resolved
    and explicitly negated statements all have label 0 for this narrow task.
    """
    rng = np.random.default_rng(seed)
    concepts = [
        'cough',
        'pain',
        'fever',
        'nausea',
        'fatigue',
        'wheeze',
        'dizziness',
    ]
    families = [
        ('currently reports {c}', 'denies {c}'),
        ('{c} is present today', 'no evidence of {c}'),
        ('ongoing {c} noted', 'prior {c} resolved'),
        ('experiencing {c} now', 'possible {c}, not confirmed'),
        ('{c} persists at review', 'history of {c}, now absent'),
        ('active complaint of {c}', 'without current {c}'),
        ('{c} confirmed on assessment', 'query {c}, uncertain'),
        ('describes current {c}', 'previous {c} has settled'),
        ('{c} still reported', 'explicitly rules out {c}'),
        ('today endorses {c}', 'cannot establish {c} today'),
        ('states {c} continues', 'formerly experienced {c}'),
        ('ongoing symptom: {c}', 'negative for {c}'),
    ]
    records, labels, groups = [], [], []
    for i in range(n_groups):
        family = i % len(families)
        c = concepts[(i // len(families) + family) % len(concepts)]
        context = (
            f'Routine review; {rng.choice(concepts)} discussed separately. '
        )
        for label, phrase in [
            (1, families[family][0]),
            (0, families[family][1]),
        ]:
            records.append(context + phrase.format(c=c))
            labels.append(label)
            groups.append(f'phrase-family-{family:02d}')
    return records, np.asarray(labels), np.asarray(groups)


def tokenise(text):
    return re.findall(r"\b[\w']+\b", text.lower())


def text_representations(text, split, length=24):
    train = np.flatnonzero(split == 'train')
    training = [text[i] for i in train]
    vocab = {'<PAD>': 0, '<UNK>': 1}
    for word in sorted(
        {word for sentence in training for word in tokenise(sentence)}
    ):
        vocab[word] = len(vocab)
    ids = np.zeros((len(text), length), dtype=np.int64)
    for i, sentence in enumerate(text):
        seq = [vocab.get(word, 1) for word in tokenise(sentence)][:length]
        ids[i, : len(seq)] = seq
    vectors = {}
    for name, vectoriser in [
        ('counts', CountVectorizer()),
        ('tfidf', TfidfVectorizer()),
    ]:
        vectoriser.fit(training)
        vectors[name] = vectoriser.transform(text).toarray().astype(np.float32)
    co = np.zeros((len(vocab), len(vocab)), dtype=np.float32)
    for sentence in ids[train]:
        seq = sentence[sentence != 0]
        for j, word in enumerate(seq):
            for other in seq[max(0, j - 2) : j + 3]:
                if word != other:
                    co[word, other] += 1
    # Static distributional vectors fitted only on training token co-occurrences.
    static = TruncatedSVD(
        n_components=min(8, len(vocab) - 1), random_state=44
    ).fit_transform(np.log1p(co))
    mask = ids != 0
    if not mask.any(1).all():
        raise ValueError('Empty token sequence.')
    vectors['static_svd'] = (static[ids] * mask[..., None]).sum(1) / mask.sum(
        1, keepdims=True
    )
    return vectors, ids, vocab


# ========================= 03. Signals and Motion ============================
def signal_data(n_groups=90, repeats=2, fs=128, seed=45):
    """Artificial two-channel oscillations, not physiological ECG/EEG."""
    rng = np.random.default_rng(seed)
    groups = np.repeat(
        [f'oscillator-{i:04d}' for i in range(n_groups)], repeats
    )
    y = np.repeat(np.arange(n_groups) % 2, repeats)
    t = np.arange(fs) / fs
    phases = rng.uniform(0, 2 * np.pi, (len(y), 2, 1))
    f = np.where(y == 0, 6.0, 14.0)[:, None, None]
    x = np.sin(2 * np.pi * f * t + phases) + rng.normal(
        0, 0.3, phases.shape[:-1] + (fs,)
    )
    return x.astype(np.float32), y, groups, t


def filter_signal(x, fs, low=2, high=30, *, causal=True):
    if not 0 < low < high < fs / 2:
        raise ValueError('Filter bounds must lie below Nyquist.')
    sos = signal.butter(4, [low, high], fs=fs, btype='bandpass', output='sos')
    func = signal.sosfilt if causal else signal.sosfiltfilt
    return func(sos, x, axis=-1).astype(np.float32)


def spectral_features(x, fs):
    freq, psd = signal.welch(x, fs=fs, nperseg=min(x.shape[-1], fs), axis=-1)
    df = freq[1] - freq[0]
    bands = [(2, 9), (9, 20), (20, 30)]
    values = [x.mean(-1), np.sqrt((x * x).mean(-1)), x.std(-1)]
    values.extend(
        psd[..., (freq >= lo) & (freq < hi)].sum(-1) * df for lo, hi in bands
    )
    return np.concatenate(values, axis=1).astype(np.float32)


def lead_mask(x, available):
    available = np.asarray(available)
    if (
        available.dtype != bool
        or x.ndim != 3
        or available.shape != x.shape[:2]
        or not np.isfinite(x[available]).all()
    ):
        raise ValueError('Lead mask must be N,C.')
    mask = np.broadcast_to(available[..., None], x.shape)
    return np.concatenate((np.where(mask, x, 0), mask.astype(np.float32)), 1)


def motion_data(n=120, seed=46):
    """Four-node abstract articulated chain; arbitrary coordinate units."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    y = np.arange(n) % 2
    angles = np.sin(
        (y + 1)[:, None, None] * t[None, :, None]
        + rng.uniform(0, 2 * np.pi, (n, 1, 3))
    )
    segments = np.stack((np.cos(angles), np.sin(angles)), axis=1)
    x = np.concatenate((np.zeros((n, 2, 64, 1)), np.cumsum(segments, -1)), -1)
    adjacency = np.eye(4, k=1) + np.eye(4, k=-1)
    return (
        x.astype(np.float32),
        y,
        np.array([f'chain-{i:04d}' for i in range(n)]),
        adjacency,
    )


# ======================== 04. Structured and Molecular =======================
def tabular_data(n=240, seed=47):
    rng = np.random.default_rng(seed)
    age = rng.normal(60, 13, n)
    laboratory = rng.normal(5, 1.5, n)
    category = rng.choice(['A', 'B', 'C'], n)
    y = (
        0.03 * (age - 60)
        + 0.6 * (laboratory - 5)
        + 0.8 * (category == 'C')
        + rng.normal(0, 0.7, n)
        > 0
    ).astype(int)
    lab_missing = rng.random(n) < 0.15
    laboratory[lab_missing] = np.nan
    table = pd.DataFrame(
        {
            'age_simulated': age,
            'assay_simulated': laboratory,
            'code_example': category,
        }
    )
    return table, y, np.array([f'clinical-sim-{i:04d}' for i in range(n)])


def fit_tabular(table, split):
    pre = ColumnTransformer(
        [
            (
                'numeric',
                make_pipeline(
                    SimpleImputer(strategy='median', add_indicator=True),
                    StandardScaler(),
                ),
                ['age_simulated', 'assay_simulated'],
            ),
            (
                'categorical',
                OneHotEncoder(handle_unknown='ignore', sparse_output=False),
                ['code_example'],
            ),
        ]
    )
    pre.fit(table.loc[split == 'train'])
    return pre.transform(table).astype(np.float32), pre


def molecular_data(n=180, seed=48):
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 2
    rates = np.full((n, 16), 5.0)
    rates[y == 1, :4] = 12
    counts = rng.poisson(rates).astype(np.float32)
    # Defined assay count scale; not actual gene expression or clinical labels.
    x = np.log1p(counts / counts.sum(1, keepdims=True) * 1000)
    return x, y, np.array([f'assay-sim-{i:04d}' for i in range(n)])


# ======================= 05. Independent Signal Examples ======================
def physiological_reference(kind, n_groups=60, repeats=2, seed=51):
    """Distinct simulated tasks with known event times, units and masks.

    Returned signals are N,C,T. Labels describe the specified simulation
    parameter only. They are not clinical labels or recorded physiology.
    """
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(n_groups) % 2, repeats)
    groups = np.repeat(
        [f'{kind}-sim-{i:04d}' for i in range(n_groups)], repeats
    )
    n = len(y)
    if kind == 'ecg':
        fs = 128
        t = np.arange(4 * fs) / fs
        rate = np.where(y == 0, 1.1, 1.55)
        phase = (rate[:, None] * t + rng.uniform(0, 1, (n, 1))) % 1
        # Analytic P, Q, R, S and T waves in a simplified periodic cycle.
        waves = sum(
            a * np.exp(-0.5 * ((phase - m) / w) ** 2)
            for a, m, w in [
                (0.12, 0.15, 0.035),
                (-0.15, 0.35, 0.018),
                (1.0, 0.4, 0.022),
                (-0.25, 0.45, 0.018),
                (0.25, 0.7, 0.07),
            ]
        )
        x = np.stack((waves, 0.65 * waves), axis=1)
        x += rng.normal(0, 0.035, x.shape)
        units = 'mV'
        channels = ['sim_lead_A', 'sim_lead_B']
        target = 'cycle_rate'
    elif kind == 'eeg':
        fs = 128
        t = np.arange(2 * fs) / fs
        freq = np.where(y == 0, 9.0, 18.0)[:, None, None]
        phase = rng.uniform(0, 2 * np.pi, (n, 2, 1))
        x = 12 * np.sin(2 * np.pi * freq * t + phase) + rng.normal(
            0, 3, (n, 2, len(t))
        )
        units = 'uV'
        channels = ['sim_EEG_A', 'sim_EEG_B']
        target = 'oscillation_band'
    elif kind == 'vep':
        fs = 128
        t = np.arange(-32, 96) / fs
        latency = np.where(y == 0, 0.10, 0.16)[:, None]
        wave = 5 * np.exp(-0.5 * ((t - latency) / 0.025) ** 2) - 2 * np.exp(
            -0.5 * ((t - 0.06) / 0.018) ** 2
        )
        x = wave[:, None, :] + rng.normal(0, 0.8, (n, 1, len(t)))
        units = 'uV'
        channels = ['sim_occipital']
        target = 'evoked_latency'
    elif kind == 'pupil':
        fs = 64
        t = np.arange(-32, 160) / fs
        response = np.exp(-0.5 * ((t - 0.8) / 0.35) ** 2) * (t >= 0)
        x = (3.5 + np.where(y == 0, 0.25, 0.65)[:, None] * response)[
            :, None, :
        ]
        x += rng.normal(0, 0.04, x.shape)
        units = 'mm'
        channels = ['sim_diameter']
        target = 'response_amplitude'
    elif kind == 'imu':
        fs = 64
        t = np.arange(4 * fs) / fs
        phase = 2 * np.pi * np.where(y == 0, 1.0, 1.6)[
            :, None
        ] * t + rng.uniform(0, 6, (n, 1))
        x = np.stack(
            (
                1.5 * np.sin(phase),
                0.7 * np.cos(phase),
                9.81 + 0.8 * np.sin(2 * phase),
            ),
            axis=1,
        )
        x += rng.normal(0, 0.15, x.shape)
        units = 'm/s^2'
        channels = ['sensor_x', 'sensor_y', 'sensor_z']
        target = 'gait_cycle_rate'
    else:
        raise ValueError(f'Unknown simulation {kind}')
    valid = np.ones(x.shape, dtype=bool)
    if kind == 'pupil':
        # Simulated blink gaps: stored as missing, not zero diameter.
        for i in range(n):
            j = rng.integers(40, len(t) - 12)
            valid[i, 0, j : j + 8] = False
    x = np.where(valid, x, np.nan).astype(np.float32)
    return (
        x,
        y,
        groups,
        t,
        valid,
        dict(
            kind=kind,
            fs=fs,
            units=units,
            channels=channels,
            target=target,
            time_unit='s',
            data_status='synthetic',
        ),
    )


def physiological_descriptors(x, t, valid, meta):
    """Mask-aware domain-specific features with explicit units and timebase.

    Interpolation is used only for offline PSD/peaks; report validity and
    do not interpret interpolated samples as observed measurements.
    """
    x, t, valid = np.asarray(x), np.asarray(t), np.asarray(valid)
    if (
        x.ndim != 3
        or valid.dtype != bool
        or valid.shape != x.shape
        or t.shape != (x.shape[-1],)
        or not np.allclose(np.diff(t), 1 / meta['fs'])
        or not np.isfinite(x[valid]).all()
        or np.any(valid.sum(-1) < 3)
    ):
        raise ValueError('Invalid signal/timebase/observation mask.')
    filled = np.empty_like(x)
    for i, c in np.ndindex(x.shape[:2]):
        filled[i, c] = np.interp(t, t[valid[i, c]], x[i, c, valid[i, c]])
    kind = meta['kind']
    fs = meta['fs']
    u = meta['units']
    rows, names, units = [], [], []

    def add(name, values, unit):
        rows.append(values.reshape(len(x), -1))
        names.extend(f'{name}_{c}' for c in meta['channels'])
        units.extend([unit] * x.shape[1])

    observed = np.where(valid, x, np.nan)
    add('valid_fraction', valid.mean(-1), '1')
    add('mean', np.nanmean(observed, axis=-1), u)
    add('rms', np.sqrt(np.nanmean(observed**2, axis=-1)), u)
    add('sd', np.nanstd(observed, axis=-1), u)
    if kind in {'ecg', 'ptbxl', 'eeg', 'imu'}:
        # For ECG, use a cautious peak-rate descriptor, not a clinical QRS detector.
        if kind in {'ecg', 'ptbxl'}:
            filtered = filter_signal(
                filled, fs, low=0.5, high=min(40, fs / 2 - 0.5), causal=False
            )
            peaks = np.zeros(x.shape[:2])
            rr = np.zeros_like(peaks)
            for i, c in np.ndindex(x.shape[:2]):
                a = filtered[i, c]
                idx, _ = signal.find_peaks(
                    np.abs(a),
                    distance=int(0.3 * fs),
                    prominence=max(0.01, 0.5 * np.std(a)),
                )
                peaks[i, c] = len(idx) / (len(t) / fs)
                rr[i, c] = np.median(np.diff(idx)) / fs if len(idx) > 1 else 0
            add('peak_rate', peaks, 'Hz')
            add('median_peak_interval_or_zero', rr, 's')
            add(
                'interval_defined',
                (peaks * len(t) / fs >= 2).astype(float),
                '1',
            )
        freq, psd = signal.welch(
            filled, fs=fs, nperseg=min(int(fs * 2), len(t)), axis=-1
        )
        df = freq[1] - freq[0]
        bands = (
            [(0.5, 3), (3, 8), (8, 13), (13, 30)]
            if kind != 'imu'
            else [(0.5, 1.3), (1.3, 2.5), (2.5, 8)]
        )
        for low, high in bands:
            add(
                f'power_{low}_{high}_Hz',
                psd[..., (freq >= low) & (freq < high)].sum(-1) * df,
                f'{u}^2',
            )
        add(
            'dominant_frequency',
            freq[np.argmax(psd[..., 1:], axis=-1) + 1],
            'Hz',
        )
    if kind in {'vep', 'pupil'}:
        base = t < 0
        post = t >= 0
        if (
            not base.any()
            or not post.any()
            or np.any(valid[..., base].sum(-1) == 0)
        ):
            raise ValueError(
                'A measured pre-event baseline and post-event interval are required.'
            )
        baseline = np.nanmean(observed[..., base], axis=-1)
        corrected = filled - baseline[..., None]
        response = corrected[..., post]
        add('baseline', baseline, u)
        add('peak_response', response.max(-1), u)
        add('peak_latency', t[post][response.argmax(-1)], 's')
        add('mean_response', response.mean(-1), u)
    if kind == 'imu':
        # Magnitude in the sensor frame; no orientation or gravity removal inferred.
        magnitude = np.linalg.norm(filled, axis=1)
        rows.append(magnitude.std(-1)[:, None])
        names.append('magnitude_sd')
        units.append(u)
    return (
        np.concatenate(rows, axis=1).astype(np.float32),
        names,
        units,
        filled,
    )


def temporal_mask_input(x, observed):
    """Value channels followed by element-level observation channels."""
    x, observed = np.asarray(x), np.asarray(observed)
    if (
        x.ndim != 3
        or observed.dtype != bool
        or x.shape != observed.shape
        or not np.isfinite(x[observed]).all()
    ):
        raise ValueError('Aligned boolean element mask required.')
    return np.concatenate(
        (np.where(observed, x, 0), observed.astype(np.float32)), axis=1
    ).astype(np.float32)


# =================== 06. Structured and Molecular Vocabulary ==================
class CategoricalVocabulary:
    """Fit on training values; 0 unknown, 1 missing, known codes start at 2."""

    def fit(self, values):
        self.mapping_ = {
            v: i + 2
            for i, v in enumerate(
                sorted(set(str(v) for v in values if not pd.isna(v)))
            )
        }
        return self

    def transform(self, values):
        return np.asarray(
            [
                1 if pd.isna(v) else self.mapping_.get(str(v), 0)
                for v in values
            ],
            dtype=np.int64,
        )

    @property
    def size(self):
        return len(self.mapping_) + 2


def fit_categorical_tabular(table, split):
    """Numeric scaling, explicit missing indicators and a category ID column."""
    train = split == 'train'
    numeric = table[['age_simulated', 'assay_simulated']].to_numpy(float)
    if np.isinf(numeric).any() or np.isnan(numeric[train]).all(0).any():
        raise ValueError('Unusable numeric training column.')
    imputer = SimpleImputer(strategy='median').fit(numeric[train])
    scaler = StandardScaler().fit(imputer.transform(numeric[train]))
    z = scaler.transform(imputer.transform(numeric))
    vocab = CategoricalVocabulary().fit(table.loc[train, 'code_example'])
    cat = vocab.transform(table.code_example)
    return (
        np.column_stack((z, np.isnan(numeric), cat)).astype(np.float32),
        imputer,
        scaler,
        vocab,
    )


def molecular_tokens(counts, feature_ids, vocabulary, scale=1000.0):
    """Map ordered assay features to a frozen vocabulary; unknown is 0.

    Input rows are independent specimens. Retain unknown-token mass, zero
    libraries and actual feature ordering rather than silently reindexing.
    """
    counts = np.asarray(counts, dtype=float)
    if (
        counts.ndim != 2
        or counts.shape[1] != len(feature_ids)
        or len(set(feature_ids)) != len(feature_ids)
        or not np.isfinite(counts).all()
        or (counts < 0).any()
        or not np.allclose(counts, np.rint(counts))
        or not np.isfinite(scale)
        or scale <= 0
    ):
        raise ValueError('Invalid ordered nonnegative integer assay counts.')
    totals = counts.sum(1, keepdims=True)
    z = np.log1p(
        np.divide(
            counts * scale, totals, out=np.zeros_like(counts), where=totals > 0
        )
    )
    ids = np.asarray([vocabulary.get(key, 0) for key in feature_ids])
    return (
        z.astype(np.float32),
        np.broadcast_to(ids, counts.shape).copy(),
        totals[:, 0] > 0,
    )


def molecular_count_data(n=180, seed=48):
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 2
    rates = np.full((n, 16), 5.0)
    rates[y == 1, :4] = 12
    return (
        rng.poisson(rates),
        y,
        np.array([f'assay-sim-{i:04d}' for i in range(n)]),
        [f'SIM_GENE_{i:02d}' for i in range(16)],
    )


# ========================= 07. Pixel Texture and Shape ========================
def pixel_texture_features(x, levels=8):
    """Global same-input intensity/texture; fixed pixel offset, no physical units.

    Quantisation uses each image's finite min/max. The symmetric horizontal
    grey-level co-occurrence matrix is normalised to sum to one.
    """
    x = np.asarray(x)
    if (
        x.ndim != 4
        or x.shape[1] != 1
        or x.shape[-1] < 2
        or not np.isfinite(x).all()
        or levels < 2
    ):
        raise ValueError('Expected finite N,1,H,W image array.')
    rows = []
    i, j = np.indices((levels, levels))
    for img in x[:, 0]:
        span = img.max() - img.min()
        q = (
            np.zeros(img.shape, dtype=int)
            if span == 0
            else np.minimum(
                levels - 1, ((img - img.min()) / span * levels).astype(int)
            )
        )
        pair = np.bincount(
            (q[:, :-1] * levels + q[:, 1:]).ravel(), minlength=levels**2
        ).reshape(levels, levels)
        p = (pair + pair.T) / (2 * pair.sum())
        rows.append(
            [
                img.mean(),
                img.std(),
                *np.quantile(img, [0.25, 0.75]),
                np.sum((i - j) ** 2 * p),
                np.sum(p * p),
                np.sum(p / (1 + (i - j) ** 2)),
            ]
        )
    return np.asarray(rows, dtype=np.float32)


def physical_volume(mask, affine):
    """Volume of a known binary voxel mask on an affine mm coordinate grid."""
    mask, affine = np.asarray(mask), np.asarray(affine, dtype=float)
    if (
        mask.dtype != bool
        or mask.ndim != 3
        or affine.shape != (4, 4)
        or not np.isfinite(affine).all()
        or not np.allclose(affine[3], [0, 0, 0, 1])
        or abs(np.linalg.det(affine[:3, :3])) < 1e-12
    ):
        raise ValueError(
            'Valid boolean volume and nonsingular 4x4 physical affine required.'
        )
    return float(mask.sum() * abs(np.linalg.det(affine[:3, :3])))


# =================== 08. Fixed-probe Oscillator Robustness ====================
def oscillator_robustness(
    encoder,
    embedding,
    waveform,
    available,
    y,
    groups,
    split,
    device,
    *,
    seed=45,
):
    """Evaluate the original oscillator probe under matched held-out perturbations."""
    import torch

    train, test = split == "train", split == "test"
    probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    probe.fit(embedding[train], y[train])

    rng = np.random.default_rng(seed)
    clean = waveform[test]
    original_mask = available[test]
    noisy = clean + rng.normal(0, 0.5, clean.shape).astype(np.float32)
    missing_lead = original_mask.copy()
    missing_lead[:, 0] = False
    shifted = np.roll(clean, 8, axis=-1)
    downsampled = signal.resample_poly(clean, 1, 2, axis=-1)
    restored = signal.resample_poly(downsampled, 2, 1, axis=-1).astype(
        np.float32
    )
    cases = (
        ("clean", clean, original_mask),
        ("noise_0.5", noisy, original_mask),
        ("lead_0_missing", clean, missing_lead),
        ("time_shift_8", shifted, original_mask),
        ("resample_64_to_128", restored, original_mask),
    )
    results = []
    with torch.inference_mode():
        for condition, values, mask in cases:
            inputs = torch.as_tensor(lead_mask(values, mask), device=device)
            z = encoder(inputs).cpu().numpy()
            scores = classification_scores(
                y[test], probe.predict(z), groups[test]
            )
            results.append({"condition": condition, **scores})
    return results
