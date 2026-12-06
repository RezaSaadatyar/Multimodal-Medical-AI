# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Optional local BioRED/BC5CDR-format experiments and source inspection.

Obtain permitted source files from official releases in the runtime. This
module does not download, redistribute or invent reference annotations.
"""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from rag_extraction import ENTITY_COLUMNS, fit_token_classifier, set_metrics


# ============================= 01. read pubtator =============================
def read_pubtator(files):
    """Read split-labelled PubTator text; fail on incompatible offset conventions.

    Expected title/abstract headers, six-field entity rows and relation rows
    (document, label, entity ID, entity ID[, novelty]). Composite IDs are
    preserved; no mention-level evidence spans are fabricated for relations.
    """
    docs, entities, relations = [], [], []
    for split, path in files.items():
        for block in Path(path).read_text(encoding="utf-8").strip().split("\n\n"):
            headers, annotations = {}, []
            for line in block.splitlines():
                if "|t|" in line or "|a|" in line:
                    doc, kind, text = line.split("|", 2)
                    if kind not in {"t", "a"} or kind in headers:
                        raise ValueError(f"Unexpected document header: {doc}")
                    headers[kind] = (doc, text)
                elif line.strip():
                    annotations.append(line.split("\t"))
            if set(headers) != {"t", "a"} or headers["t"][0] != headers["a"][0]:
                raise ValueError(f"Incompatible PubTator document in {path}")
            doc = headers["t"][0]
            text = headers["t"][1] + " " + headers["a"][1]
            docs.append(dict(doc_id=doc, group_id=doc, split=split, text=text,
                             source_kind="permitted_biomedical"))
            for fields in annotations:
                if fields[0] != doc:
                    raise ValueError("Annotation/document ID mismatch")
                if len(fields) == 6 and fields[1].isdigit() and fields[2].isdigit():
                    start, end = int(fields[1]), int(fields[2])
                    if not 0 <= start < end <= len(text) or text[start:end] != fields[3]:
                        raise ValueError(f"Source offset convention incompatible for {doc}")
                    entities.append(dict(doc_id=doc, start=start, end=end, surface=fields[3],
                                         entity_type=fields[4], concept_id=fields[5]))
                elif len(fields) in (4, 5):
                    relations.append(dict(doc_id=doc, predicate=fields[1],
                                          subject=fields[2], object=fields[3],
                                          novelty=fields[4] if len(fields) == 5 else "not_annotated"))
                else:
                    raise ValueError(f"Unsupported source annotation in {doc}")
    docs = pd.DataFrame(docs)
    ents = pd.DataFrame(entities, columns=ENTITY_COLUMNS)
    rels = pd.DataFrame(relations, columns=["doc_id", "predicate", "subject", "object", "novelty"])
    if docs.doc_id.duplicated().any() or set(docs.split) != {"train", "validation", "test"}:
        raise ValueError("Official document partitions overlap or are incomplete")
    if docs.text.str.casefold().str.replace(r"\s+", " ", regex=True).duplicated().any():
        raise ValueError("Duplicate document text; resolve source overlap first")
    if ents.duplicated(["doc_id", "start", "end", "entity_type"]).any():
        raise ValueError("Ambiguous duplicate annotation spans")
    for doc, local in ents.groupby("doc_id"):
        spans = local.sort_values(["start", "end"])
        if len(spans) > 1 and (spans.start.iloc[1:].to_numpy() < spans.end.iloc[:-1].to_numpy()).any():
            raise ValueError("Nested spans require a different NER representation")
    return docs, ents, rels


# =========================== 02. training lexicon ============================
def training_lexicon(docs, entities):
    """Train-only unambiguous mention-to-concept baseline, not a UMLS linker."""
    train = set(docs.loc[docs.split == "train", "doc_id"])
    vocab = {}
    for term, group in entities[entities.doc_id.isin(train)].groupby(
            entities.surface.str.casefold()):
        pairs = set(zip(group.entity_type, group.concept_id))
        if len(pairs) == 1:
            vocab[term] = next(iter(pairs))
    return vocab


# ========================== 03. real ner benchmark ===========================
def real_ner_benchmark(docs, gold, predictor=None):
    """Evaluate actual annotation spans with train-only concept mapping."""
    vocab = training_lexicon(docs, gold)
    pred = fit_token_classifier(docs, gold, vocab) if predictor is None else predictor(docs, gold, vocab)
    rows = []
    for split, part in docs.groupby("split"):
        ids = set(part.doc_id)
        ref, found = gold[gold.doc_id.isin(ids)], pred[pred.doc_id.isin(ids)]
        for task, keys in [
            ("span", ["doc_id", "start", "end", "entity_type"]),
            ("linked_span", ["doc_id", "start", "end", "entity_type", "concept_id"]),
        ]:
            rows.append(dict(split=split, task=task, documents=len(ids),
                             **set_metrics(ref, found, keys)))
    return pred, pd.DataFrame(rows)


# ============================= 04. pair features =============================
def pair_features(text, a, b):
    """Document-level lexical/context baseline; no target or label features."""
    words = text.lower().split()
    features = {"left_type": a["entity_type"], "right_type": b["entity_type"],
                "distance": abs(a["start"] - b["start"])}
    for word in set(words):
        features["token=" + word] = 1
    return features


# ============================ 05. relation pairs =============================
def relation_pairs(docs, entities, relations):
    """Unordered document concept-pair candidates, with explicit no-edge labels.

    BioRED relation direction is not inferred. Multiple labels on a pair are
    excluded from this single-label baseline and counted explicitly.
    """
    xs, ys, keys, ambiguous = [], [], [], []
    for row in docs.to_dict("records"):
        doc = row["doc_id"]
        local = entities[(entities.doc_id == doc) & entities.concept_id.ne("")]
        concepts = local.drop_duplicates("concept_id").sort_values("concept_id").to_dict("records")
        refs = defaultdict(set)
        for rel in relations[relations.doc_id == doc].to_dict("records"):
            refs[tuple(sorted([rel["subject"], rel["object"]]))].add(rel["predicate"])
        found = set()
        for a, b in combinations(concepts, 2):
            key = (a["concept_id"], b["concept_id"])
            found.add(key)
            labels = refs.get(key, set())
            if len(labels) > 1:
                ambiguous.append(dict(doc_id=doc, subject=key[0], object=key[1], reason="multiple_labels"))
                continue
            xs.append(pair_features(row["text"], a, b))
            ys.append(next(iter(labels)) if labels else "NO_RELATION")
            keys.append(dict(doc_id=doc, split=row["split"], subject=key[0], object=key[1]))
        for key in refs.keys() - found:
            ambiguous.append(dict(doc_id=doc, subject=key[0], object=key[1], reason="unresolved_pair"))
    return xs, ys, pd.DataFrame(keys), pd.DataFrame(ambiguous, columns=[
        "doc_id", "subject", "object", "reason"])


# ========================== 06. relation classifier ==========================
def relation_classifier(docs, gold_entities, gold_relations):
    """Gold-entity conditional relation classification, not end-to-end RE."""
    x, y, pairs, excluded = relation_pairs(docs, gold_entities, gold_relations)
    train = pairs.split.eq("train").to_numpy()
    vec = DictVectorizer()
    vec.fit([f for f, keep in zip(x, train) if keep])
    model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    model.fit(vec.transform([f for f, keep in zip(x, train) if keep]),
              [label for label, keep in zip(y, train) if keep])
    pairs["reference"] = y
    pairs["prediction"] = model.predict(vec.transform(x))
    metrics = []
    for split, group in pairs.groupby("split"):
        fields = ["doc_id", "subject", "object", "predicate"]
        ref = group[group.reference != "NO_RELATION"].rename(columns={"reference": "predicate"})
        pred = group[group.prediction != "NO_RELATION"].rename(columns={"prediction": "predicate"})
        metrics.append(dict(split=split, eligible_pairs=len(group),
                            **set_metrics(ref, pred, fields)))
    return pairs, excluded, pd.DataFrame(metrics)


# ============================ 07. inspect primekg ============================
def inspect_primekg(path, rows=10000):
    """Read a bounded licensed local reference graph sample, not a clinical KG."""
    frame = pd.read_csv(path, nrows=rows)
    required = {"relation", "x_id", "x_type", "y_id", "y_type"}
    if not required <= set(frame.columns):
        raise ValueError(f"Unexpected PrimeKG schema: {sorted(frame.columns)}")
    return frame.groupby(["relation", "x_type", "y_type"], dropna=False).size().rename("sample_rows").reset_index()
