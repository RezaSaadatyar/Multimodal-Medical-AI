# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Text preparation and independent biomedical QA case construction."""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline

LABELS = ("no", "maybe", "yes")
DATASET_ID = "qiaojin/PubMedQA"


# ======================= 01. Text and Token Boundaries =======================
def normalise(text):
    """Preserve original source separately for span offsets."""
    return " ".join(unicodedata.normalize("NFC", str(text)).split())


def tokens(text):
    return re.findall(r"\d+(?:\.\d+)?|[\w]+|[^\w\s]", normalise(text))


def bpe_demo(words, merges=8):
    """Deterministic character-level merge exercise, not a pretrained tokenizer."""
    from collections import Counter
    vocab = Counter(tuple(w) + ("</w>",) for w in words)
    history = []
    for _ in range(merges):
        pairs = Counter()
        for seq, count in vocab.items():
            for pair in zip(seq, seq[1:]):
                pairs[pair] += count
        if not pairs:
            break
        pair = min(pairs, key=lambda p: (-pairs[p], p))
        new = Counter()
        for seq, count in vocab.items():
            out, i = [], 0
            while i < len(seq):
                if tuple(seq[i:i+2]) == pair:
                    out.append("".join(pair))
                    i += 2
                else:
                    out.append(seq[i])
                    i += 1
            new[tuple(out)] += count
        vocab = new
        history.append({"pair": list(pair), "count": pairs[pair]})
    return history, vocab


# =========================== 02. Independent Cases ===========================
def synthetic_cases():
    """Fictional research abstracts, not clinical observations or medical advice."""
    rows = []
    for i, topic in enumerate(("sleep", "mobility", "breathing", "memory",
                               "vision", "hearing", "balance", "fatigue",
                               "attention", "exercise", "nutrition", "pain",
                               "walking", "speech", "grip", "reaction",
                               "posture", "coordination", "reading", "rest",
                               "alertness", "recovery", "dexterity", "gait")):
        for label, finding in zip(LABELS, (
            "The study found no improvement in the measured outcome.",
            "The study was inconclusive about improvement.",
            "The study reported improvement in the measured outcome.",
        )):
            for variant, question in enumerate((
                f"Did the fictional {topic} study find improvement?",
                f"Was improvement reported in the fictional {topic} study?",
            )):
                rows.append(dict(case_id=f"synthetic-{i}-{label}-{variant}",
                                 group=f"topic-{i}", question=question,
                                 context=f"Fictional study of {topic}. {finding}",
                                 label=label, source="synthetic",
                                 revision="mma07-synthetic-v1"))
    return pd.DataFrame(rows)


def load_cases(source="synthetic", *, cache_dir=None, revision=None):
    """Acquire public QA only after checking source-specific reuse terms."""
    if source == "synthetic":
        return synthetic_cases()
    if source != "pubmedqa":
        raise ValueError("Choose synthetic or pubmedqa.")
    from datasets import load_dataset
    from huggingface_hub import HfApi
    revision = revision or HfApi().dataset_info(DATASET_ID).sha
    ds = load_dataset(DATASET_ID, "pqa_labeled", split="train",
                      revision=revision, cache_dir=str(cache_dir))
    rows = []
    for x in ds:
        # long_answer and final_decision are not available to model inputs.
        rows.append(dict(case_id=str(x["pubid"]), group=str(x["pubid"]),
                         question=x["question"],
                         context="\n".join(x["context"]["contexts"]),
                         label=x["final_decision"], source=source,
                         revision=revision))
    return pd.DataFrame(rows)


def grouped_cases(frame, seed=42):
    """Connect duplicate questions/contexts before splitting real documents.

    Synthetic questions deliberately repeat across label conditions within a
    topic; the topic is the independent unit. Exact normalised duplicates and conservative question near-duplicates
    are connected in real data. Semantic paraphrase overlap may remain.
    """
    f = frame.copy().reset_index(drop=True)
    if f.case_id.duplicated().any() or f.group.isna().any():
        raise ValueError("Require unique cases and explicit groups.")
    if not set(f.label).issubset(LABELS):
        raise ValueError("Unexpected answer label.")
    parent = {g: g for g in f.group}
    def find(g):
        while parent[g] != g:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g
    seen = {}
    for row in f.itertuples():
        if row.source == "synthetic":
            continue
        for field in ("question", "context"):
            key = (field, normalise(getattr(row, field)).casefold())
            if key in seen:
                parent[find(row.group)] = find(seen[key])
            else:
                seen[key] = row.group
    # Conservative near-duplicate question grouping for public biomedical QA.
    # Fit only for split construction, never used as a model feature.
    if not f.source.eq("synthetic").all() and len(f)>1:
        from sklearn.neighbors import NearestNeighbors
        qvec = TfidfVectorizer(analyzer="char", ngram_range=(3,5)).fit_transform(
            f.question.map(lambda t: normalise(t).casefold()))
        neighbours = NearestNeighbors(metric="cosine", algorithm="brute").fit(qvec)
        distances, indices = neighbours.radius_neighbors(qvec, radius=.08)
        groups = f.group.to_numpy()
        for i, candidates in enumerate(indices):
            for j in candidates:
                parent[find(groups[i])] = find(groups[j])
    f["group"] = f.group.map(find)
    first = GroupShuffleSplit(n_splits=1, test_size=.4, random_state=seed)
    tr, rest = next(first.split(f, groups=f.group))
    second = GroupShuffleSplit(n_splits=1, test_size=.5, random_state=seed+1)
    va, te = next(second.split(f.iloc[rest], groups=f.group.iloc[rest]))
    f["split"] = ""
    f.loc[tr, "split"] = "train"
    f.loc[rest[va], "split"] = "validation"
    f.loc[rest[te], "split"] = "test"
    validate_cases(f)
    return f


def validate_cases(f):
    if f.case_id.duplicated().any() or f.group.isna().any():
        raise ValueError("Invalid case identity.")
    if set(f.split) != {"train", "validation", "test"}:
        raise ValueError("Missing partition.")
    if f.groupby("group").split.nunique().max() != 1:
        raise ValueError("Group overlap between partitions.")
    if f.label.isna().any() or not set(f.label).issubset(LABELS):
        raise ValueError("Missing or unexpected QA reference label.")
    if set(f.loc[f.split.eq("train"), "label"]) != set(LABELS):
        raise ValueError("Training partition must support all three QA labels; "
                         "inspect eligibility and groups before modelling.")


def case_text(f):
    return (f.question + "\n" + f.context).tolist()


def scores(y, pred):
    report = classification_report(y, pred, labels=list(LABELS),
                                   zero_division=0, output_dict=True)
    return {"accuracy": float(np.mean(np.asarray(y) == np.asarray(pred))),
            "macro_f1": report["macro avg"]["f1-score"],
            **{f"{label}_{k}": report[label][k]
               for label in LABELS
               for k in ("precision", "recall", "f1-score", "support")}}


# ============================ 03. Text Baselines =============================
def fit_text_baseline(frame, name):
    """Fit one baseline on Train and return Validation/Test metrics and rows."""
    validate_cases(frame)
    train, validation, test = (frame[frame.split.eq(split)]
                               for split in ("train", "validation", "test"))
    vectorisers = {"count": CountVectorizer, "tfidf": TfidfVectorizer}
    if name == "prior":
        model = None
        prior = train.label.value_counts().idxmax()
    else:
        vectoriser = vectorisers[name](tokenizer=tokens, token_pattern=None,
                                      lowercase=False, ngram_range=(1, 2))
        model = make_pipeline(vectoriser, LogisticRegression(max_iter=1000))
        model.fit(case_text(train), train.label)

    metrics, predictions = [], []
    for split, part in (("validation", validation), ("test", test)):
        pred = [prior] * len(part) if model is None else model.predict(case_text(part))
        metrics.append(dict(model=name, split=split, **scores(part.label, pred)))
        predictions.extend(dict(case_id=case, model=name, split=split,
                                label=label, prediction=value)
                           for case, label, value in zip(part.case_id, part.label, pred))
    return pd.DataFrame(metrics), pd.DataFrame(predictions), model


def fit_baselines(frame):
    """Run all classical baselines through the same Train-only fit."""
    results = [fit_text_baseline(frame, name) for name in ("prior", "count", "tfidf")]
    metrics, predictions, models = zip(*results)
    return (pd.concat(metrics, ignore_index=True), pd.concat(predictions, ignore_index=True),
            dict(zip(("count", "tfidf"), models[1:])))


def fit_embedding_probe(frame, seed=42, max_vocab=2048, max_pairs=12000):
    """Train a small static skip-gram embedding and a train-only linear probe.

    This is a limited educational representation, not a pretrained word model.
    Vocabulary and sampled context pairs use training documents only.
    """
    from collections import Counter
    import torch
    from torch import nn

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    validate_cases(frame)
    train = frame.split.eq("train").to_numpy()
    texts = case_text(frame)
    tokenised = [tokens(t) for t in texts]
    counts = Counter(w for i, seq in enumerate(tokenised) if train[i] for w in seq)
    vocab = {w:i+1 for i,(w,_) in enumerate(counts.most_common(max_vocab-1))}
    sequences = [[vocab.get(w,0) for w in seq] for seq in tokenised]
    pairs = []
    for i, seq in enumerate(sequences):
        if not train[i]:
            continue
        for j, centre in enumerate(seq):
            if centre:
                for k in range(max(0,j-2),min(len(seq),j+3)):
                    if j!=k and seq[k]:
                        pairs.append((centre,seq[k]))
    if not pairs:
        raise ValueError("No train-only skip-gram pairs.")
    sample = rng.choice(len(pairs),size=min(max_pairs,len(pairs)),replace=False)
    train_pairs = torch.tensor(np.asarray(pairs)[sample],dtype=torch.long)
    emb=nn.Embedding(len(vocab)+1,32,padding_idx=0)
    head=nn.Linear(32,len(vocab)+1)
    opt=torch.optim.Adam([*emb.parameters(),*head.parameters()],lr=.01)
    for _ in range(3):
        for ix in torch.randperm(len(train_pairs)).split(128):
            centre,target=train_pairs[ix].T
            opt.zero_grad()
            loss=nn.functional.cross_entropy(head(emb(centre)),target)
            loss.backward()
            opt.step()
    with torch.no_grad():
        features=[]
        for seq in sequences:
            known=[w for w in seq if w]
            features.append(emb(torch.tensor(known)).mean(0).numpy()
                            if known else np.zeros(32,dtype=np.float32))
    features=np.stack(features)
    probe=LogisticRegression(max_iter=1000).fit(features[train],frame.label[train])
    metrics,preds=[],[]
    for split in ("validation","test"):
        mask=frame.split.eq(split).to_numpy()
        part=frame.loc[mask]
        pred=probe.predict(features[mask])
        metrics.append(dict(model="static_skipgram_probe",split=split,
                            **scores(part.label,pred)))
        preds.extend(dict(case_id=k,model="static_skipgram_probe",split=split,
                          label=y,prediction=z)
                     for k,y,z in zip(part.case_id,part.label,pred))
    return pd.DataFrame(metrics),pd.DataFrame(preds)


def write_json(path, value):
    import json
    import os
    import tempfile
    path = Path(path)
    # Replace the current JSON only after successful serialization.
    fd, temporary = tempfile.mkstemp(prefix="."+path.name+".", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
