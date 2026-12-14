# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Document-disjoint entity, linking and qualified relation experiments."""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from rag_corpus import TOPICS
from rag_generation import generate_local

ENTITY_COLUMNS = ("doc_id", "start", "end", "surface", "entity_type", "concept_id")
REL_COLUMNS = (
    "doc_id",
    "subject",
    "predicate",
    "object",
    "assertion",
    "temporal",
    "experiencer",
    "start",
    "end",
    "evidence",
)
ENTITY_TYPES = {"CONDITION", "MARKER", "ASSAY"}
PREDICATES = {"associated_with", "measured_with"}


# ============================== 01. vocabulary ===============================
def vocabulary():
    """Fictional local vocabulary, not UMLS or MeSH concept identifiers."""
    result = {t: ("CONDITION", f"toy:condition:{t}") for t in TOPICS}
    for i in range(1, len(TOPICS) + 1):
        result[f"bx{i:02d}"] = ("MARKER", f"toy:marker:BX{i:02d}")
        result[f"ax{i:02d}"] = ("ASSAY", f"toy:assay:AX{i:02d}")
    return result


# ============================== 02. entity row ===============================
def entity_row(doc_id, text, start, end, kind, vocab):
    surface = text[start:end]
    concept = vocab.get(surface.casefold(), ("", ""))
    return dict(
        doc_id=doc_id,
        start=start,
        end=end,
        surface=surface,
        entity_type=kind,
        concept_id=concept[1] if concept[0] == kind else "",
    )


# ========================= 03. synthetic annotations =========================
def synthetic_annotations():
    """Known template annotations, independent of retrieval qrels.

    Each topic belongs to exactly one split. Labels are constructed from the
    controlled text generator, not human or clinician annotations.
    """
    docs, ents, rels = [], [], []
    vocab = vocabulary()
    for i, topic in enumerate(TOPICS, 1):
        marker, assay = f"BX{i:02d}", f"AX{i:02d}"
        split = "train" if i <= 10 else "validation" if i <= 14 else "test"
        templates = [
            (
                f"The simulated record links {topic} with {marker}.",
                [(topic, "CONDITION"), (marker, "MARKER")],
                "associated_with",
                "affirmed",
                "current",
                "patient",
            ),
            (
                f"The simulated record excludes an association of {topic} with {marker}.",
                [(topic, "CONDITION"), (marker, "MARKER")],
                "associated_with",
                "negated",
                "current",
                "patient",
            ),
            (
                f"Possible historical association of {topic} with {marker} in a fictional relative.",
                [(topic, "CONDITION"), (marker, "MARKER")],
                "associated_with",
                "speculative",
                "historical",
                "relative",
            ),
            (
                f"Marker {marker} was measured with assay {assay} in a simulated study.",
                [(marker, "MARKER"), (assay, "ASSAY")],
                "measured_with",
                "affirmed",
                "current",
                "study",
            ),
            (
                f"The fictional {topic} record has no measured marker.",
                [(topic, "CONDITION")],
                "",
                "",
                "",
                "",
            ),
        ]
        for j, (text, mentions, predicate, assertion, temporal, experiencer) in enumerate(
            templates, 1
        ):
            doc = f"E{i:02d}_{j}"
            docs.append(
                dict(
                    doc_id=doc,
                    group_id=topic,
                    split=split,
                    text=text,
                    source_kind="synthetic",
                )
            )
            local = []
            for surface, kind in mentions:
                start = text.index(surface)
                local.append(entity_row(doc, text, start, start + len(surface), kind, vocab))
            ents.extend(local)
            if predicate:
                rels.append(
                    dict(
                        doc_id=doc,
                        subject=local[0]["concept_id"],
                        predicate=predicate,
                        object=local[1]["concept_id"],
                        assertion=assertion,
                        temporal=temporal,
                        experiencer=experiencer,
                        start=0,
                        end=len(text),
                        evidence=text,
                    )
                )
    return (
        pd.DataFrame(docs),
        pd.DataFrame(ents, columns=ENTITY_COLUMNS),
        pd.DataFrame(rels, columns=REL_COLUMNS),
    )


# ============================= 04. rule entities =============================
def rule_entities(doc_id, text, vocab=None):
    vocab = vocabulary() if vocab is None else vocab
    rows = []
    for term in sorted(vocab, key=lambda x: (-len(x), x)):
        for match in re.finditer(r"(?<!\w)" + re.escape(term) + r"(?!\w)", text, re.I):
            if any(match.start() < r["end"] and match.end() > r["start"] for r in rows):
                continue
            rows.append(
                entity_row(doc_id, text, match.start(), match.end(), vocab[term][0], vocab)
            )
    return sorted(rows, key=lambda r: r["start"])


# ============================== 05. word spans ===============================
def word_spans(text):
    return list(re.finditer(r"[A-Za-z0-9]+|[^\w\s]", text))


# ============================ 06. token features =============================
def token_features(words, index):
    token = words[index]
    return {
        "word": token.lower(),
        "prefix": token.lower()[:2],
        "suffix": token.lower()[-2:],
        "has_digit": any(c.isdigit() for c in token),
        "upper": token.isupper(),
        "previous": words[index - 1].lower() if index else "<START>",
        "next": words[index + 1].lower() if index + 1 < len(words) else "<END>",
    }


# ============================ 07. token examples =============================
def token_examples(documents, gold):
    rows, labels, locations = [], [], []
    for doc in documents.to_dict("records"):
        spans = word_spans(doc["text"])
        words = [m.group() for m in spans]
        mentions = gold[gold.doc_id == doc["doc_id"]].to_dict("records")
        for i, match in enumerate(spans):
            rows.append(token_features(words, i))
            label = "O"
            for ent in mentions:
                if ent["start"] <= match.start() and match.end() <= ent["end"]:
                    label = ("B-" if ent["start"] == match.start() else "I-") + ent[
                        "entity_type"
                    ]
                    break
            labels.append(label)
            locations.append((doc["doc_id"], match.start(), match.end()))
    return rows, np.asarray(labels), locations


# ============================== 08. decode bio ===============================
def decode_bio(documents, labels, locations, vocab=None):
    vocab = vocabulary() if vocab is None else vocab
    texts = documents.set_index("doc_id").text.to_dict()
    results, active = [], None
    for label, (doc, start, end) in zip(labels, locations):
        if active and (doc != active[0] or label != "I-" + active[3]):
            results.append(
                entity_row(
                    active[0], texts[active[0]], active[1], active[2], active[3], vocab
                )
            )
            active = None
        if label.startswith(("B-", "I-")):
            if active is None:
                active = [doc, start, end, label[2:]]
            else:
                active[2] = end
    if active:
        results.append(
            entity_row(active[0], texts[active[0]], active[1], active[2], active[3], vocab)
        )
    return pd.DataFrame(results, columns=ENTITY_COLUMNS)


# ========================= 09. fit token classifier ==========================
def fit_token_classifier(documents, gold, vocab=None):
    """Classical supervised BIO baseline; fit only training documents."""
    train = documents[documents.split == "train"]
    x, y, _ = token_examples(train, gold)
    vec = DictVectorizer()
    classifier = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    classifier.fit(vec.fit_transform(x), y)
    x, _, locations = token_examples(documents, gold.iloc[:0])
    pred = classifier.predict(vec.transform(x))
    return decode_bio(documents, pred, locations, vocab)


# ====================== 10. biomedical token embeddings ======================
def biomedical_token_embeddings(documents, cache_dir, device, revision=None):
    """Frozen BiomedBERT first-subtoken features with explicit offsets."""
    import torch
    from huggingface_hub import HfApi
    from transformers import AutoModel, AutoTokenizer

    model_id = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
    rev = revision or HfApi().model_info(model_id).sha
    tokenizer = AutoTokenizer.from_pretrained(
        model_id, revision=rev, cache_dir=cache_dir, use_fast=True
    )
    model = (
        AutoModel.from_pretrained(
            model_id, revision=rev, cache_dir=cache_dir, trust_remote_code=False
        )
        .to(device)
        .eval()
    )
    features, locations = [], []
    with torch.inference_mode():
        for row in documents.to_dict("records"):
            spans = word_spans(row["text"])
            words = [m.group() for m in spans]
            if not words:
                continue
            encoded = tokenizer(
                words, is_split_into_words=True, return_tensors="pt", truncation=False
            )
            if encoded.input_ids.shape[1] > 512:
                raise ValueError(
                    "Use explicitly segmented documents of at most 512 encoder tokens"
                )
            word_ids = encoded.word_ids()
            out = model(**encoded.to(device)).last_hidden_state[0].cpu().numpy()
            first = {wid: word_ids.index(wid) for wid in range(len(words))}
            for i, m in enumerate(spans):
                features.append(out[first[i]])
                locations.append((row["doc_id"], m.start(), m.end()))
    return (
        np.asarray(features),
        locations,
        {"model_id": model_id, "revision": rev, "pooling": "first_subtoken"},
    )


# ======================= 11. fit biomedical classifier =======================
def fit_biomedical_classifier(documents, gold, cache_dir, device, revision=None, vocab=None):
    features, locations, config = biomedical_token_embeddings(
        documents, cache_dir, device, revision
    )
    _, labels, reference_locations = token_examples(documents, gold)
    if locations != reference_locations:
        raise ValueError("Token-to-character alignment mismatch")
    train_ids = set(documents.loc[documents.split == "train", "doc_id"])
    mask = np.asarray([loc[0] in train_ids for loc in locations])
    classifier = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    classifier.fit(features[mask], labels[mask])
    pred = classifier.predict(features)
    return decode_bio(documents, pred, locations, vocab), config


# ========================== 12. qualified relations ==========================
def qualified_relations(documents, entities):
    """Typed relation candidates plus assertion, time and experiencer.

    This transparent controlled-language parser is not a general clinical
    negation or relation classifier; extracted assertions are not facts.
    """
    rows = []
    for doc in documents.to_dict("records"):
        text = doc["text"]
        local = entities[(entities.doc_id == doc["doc_id"]) & entities.concept_id.ne("")]
        low = text.lower()
        assertion = (
            "negated"
            if re.search(r"\b(excludes|not associated|no association)\b", low)
            else (
                "speculative"
                if re.search(r"\b(possible|suspected|may)\b", low)
                else "affirmed"
            )
        )
        temporal = "historical" if "historical" in low else "current"
        experiencer = (
            "relative" if "relative" in low else ("study" if "study" in low else "patient")
        )
        for a, b, predicate, trigger in [
            ("CONDITION", "MARKER", "associated_with", r"links|association|associated"),
            ("MARKER", "ASSAY", "measured_with", r"measured with"),
        ]:
            if not re.search(trigger, low):
                continue
            # Abstain from ambiguous Cartesian-product relations.
            heads = local[local.entity_type == a].concept_id.unique()
            tails = local[local.entity_type == b].concept_id.unique()
            if len(heads) == len(tails) == 1:
                rows.append(
                    dict(
                        doc_id=doc["doc_id"],
                        subject=heads[0],
                        predicate=predicate,
                        object=tails[0],
                        assertion=assertion,
                        temporal=temporal,
                        experiencer=experiencer,
                        start=0,
                        end=len(text),
                        evidence=text,
                    )
                )
    return pd.DataFrame(rows, columns=REL_COLUMNS)


# ============================= 13. llm entities ==============================
def llm_entities(documents, decoder, vocab=None):
    """Schema-constrained extraction comparison; count all invalid documents."""
    vocab = vocabulary() if vocab is None else vocab
    model, tok = decoder
    results, failures = [], []
    for row in documents.to_dict("records"):
        raw = generate_local(
            model,
            tok,
            "Extract mentions only. Output a JSON object with key entities, a list of "
            "objects with keys surface and entity_type. Types: CONDITION, MARKER, ASSAY. "
            "Surface must be an exact substring of the supplied fictional research text. "
            "Do not add clinical facts.",
            row["text"],
        )
        try:
            obj = json.loads(raw)
            if set(obj) != {"entities"} or not isinstance(obj["entities"], list):
                raise ValueError
            local = []
            for ent in obj["entities"]:
                if (
                    set(ent) != {"surface", "entity_type"}
                    or ent["entity_type"] not in ENTITY_TYPES
                ):
                    raise ValueError
                matches = list(re.finditer(re.escape(ent["surface"]), row["text"]))
                if not ent["surface"] or len(matches) != 1:
                    raise ValueError
                match = matches[0]
                local.append(
                    entity_row(
                        row["doc_id"],
                        row["text"],
                        match.start(),
                        match.end(),
                        ent["entity_type"],
                        vocab,
                    )
                )
            results.extend(local)
            failures.append(dict(doc_id=row["doc_id"], invalid=False, raw=raw))
        except (ValueError, TypeError, KeyError):
            failures.append(dict(doc_id=row["doc_id"], invalid=True, raw=raw))
    return pd.DataFrame(results, columns=ENTITY_COLUMNS).drop_duplicates(), pd.DataFrame(
        failures
    )


# ============================== 14. set metrics ==============================
def set_metrics(reference, prediction, keys):
    a = set(reference[list(keys)].itertuples(index=False, name=None))
    b = set(prediction[list(keys)].itertuples(index=False, name=None))
    tp = len(a & b)
    precision = tp / len(b) if b else (0.0 if a else np.nan)
    recall = tp / len(a) if a else np.nan
    f1 = 2 * tp / (len(a) + len(b)) if a or b else np.nan
    return dict(
        tp=tp, reference=len(a), predicted=len(b), precision=precision, recall=recall, f1=f1
    )


# ========================== 15. evaluate extraction ==========================
def evaluate_extraction(
    documents, gold_entities, gold_relations, entities, relations, method
):
    """Exact span/link and qualified relation F1; report each split separately."""
    rows = []
    for split, group in documents.groupby("split"):
        ids = set(group.doc_id)
        for task, a, b, keys in [
            ("span", gold_entities, entities, ("doc_id", "start", "end", "entity_type")),
            (
                "linked_span",
                gold_entities,
                entities,
                ("doc_id", "start", "end", "entity_type", "concept_id"),
            ),
            (
                "binary_relation",
                gold_relations,
                relations,
                ("doc_id", "subject", "predicate", "object"),
            ),
            (
                "qualified_event",
                gold_relations,
                relations,
                (
                    "doc_id",
                    "subject",
                    "predicate",
                    "object",
                    "assertion",
                    "temporal",
                    "experiencer",
                ),
            ),
        ]:
            metrics = set_metrics(a[a.doc_id.isin(ids)], b[b.doc_id.isin(ids)], keys)
            rows.append(
                dict(method=method, split=split, task=task, documents=len(ids), **metrics)
            )
    return pd.DataFrame(rows)


# =========================== 16. corpus extraction ===========================
def corpus_extraction(chunks, vocab=None):
    """Extract source assertions, preserving original chunk and span IDs."""
    documents = chunks.rename(columns={"chunk_id": "_chunk"}).copy()
    documents["doc_id"] = documents["_chunk"]
    entities = pd.DataFrame(
        [
            ent
            for row in documents.to_dict("records")
            for ent in rule_entities(row["doc_id"], row["text"], vocab)
        ],
        columns=ENTITY_COLUMNS,
    )
    relations = qualified_relations(documents, entities)
    return entities, relations
