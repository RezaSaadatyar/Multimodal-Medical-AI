# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Pretrained language interfaces and matched closed-set QA evaluation."""
from __future__ import annotations

import importlib.metadata
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

from text_processing import LABELS, case_text, scores, tokens, validate_cases

DECODER_ID = "Qwen/Qwen2.5-0.5B-Instruct"
ENCODER_ID = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
SYSTEM = ("Research text classification only. Answer the question using the "
          "provided passage. Return exactly yes, no, or maybe. "
          "Use maybe when the passage is inconclusive. Do not give advice.")


# ===================== 01. Model and Tokenizer Identity ======================
def versions():
    result = {}
    for package in ("torch", "transformers", "datasets", "tokenizers", "peft",
                    "accelerate", "bitsandbytes", "safetensors", "pyarrow",
                    "huggingface_hub", "numpy", "pandas", "scikit-learn", "scipy"):
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = None
    return result


def model_revision(model_id, revision=None):
    from huggingface_hub import HfApi
    return revision or HfApi().model_info(model_id).sha


def load_tokenizer(model_id, revision, cache_dir):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision,
                                       cache_dir=str(cache_dir),
                                       trust_remote_code=False)
    if tok.pad_token_id is None:
        if tok.eos_token_id is None:
            raise ValueError("Tokenizer requires a padding or EOS token.")
        tok.pad_token = tok.eos_token
    return tok


def verify_tokenizer_config(tok, config):
    """Check the tokenizer/template properties recorded by the baseline stage."""
    actual = dict(tokenizer_class=type(tok).__name__, tokenizer_size=len(tok),
                  padding_id=tok.pad_token_id, eos_id=tok.eos_token_id,
                  padding_side=tok.padding_side, truncation_side=tok.truncation_side,
                  chat_template=tok.chat_template)
    for key, value in actual.items():
        if value != config[key]:
            raise ValueError(f"Tokenizer differs from baseline configuration: {key}")


def load_decoder(model_id, revision, cache_dir, device, dtype=torch.float32):
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, cache_dir=str(cache_dir),
        trust_remote_code=False, use_safetensors=True, torch_dtype=dtype)
    return model.to(device)


def messages(question, context):
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Passage:\n{context}\n\nQuestion:\n{question}"}]


def chat_ids(tok, msgs, generation=False):
    return list(tok.apply_chat_template(msgs, tokenize=True,
                                         add_generation_prompt=generation))


def response_tokens(tok, prompt, answer):
    """Verify the rendered prompt is an exact prefix, not a guessed length."""
    prefix = chat_ids(tok, prompt, True)
    full = chat_ids(tok, prompt + [{"role": "assistant", "content": answer}])
    if full[:len(prefix)] != prefix or len(full) <= len(prefix):
        raise ValueError("Chat template does not preserve the assistant boundary.")
    return prefix, full


def eligible_cases(frame, tok, max_length):
    keep = []
    for row in frame.itertuples():
        prompt = messages(row.question, row.context)
        keep.append(all(len(response_tokens(tok, prompt, answer)[1]) <= max_length
                        for answer in LABELS))
    return frame.loc[keep].copy(), frame.loc[np.logical_not(keep),
                                            ["case_id", "split", "group"]].copy()


def input_device(model):
    return model.get_input_embeddings().weight.device


def sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


# ======================= 02. Closed-set Answer Likelihood ====================
@torch.inference_mode()
def option_scores(model, tok, prompt, max_length):
    """Likelihood of each candidate completion; no reference label is used.

    Normalised probabilities are conditional on these three alternatives,
    not calibrated clinical probabilities. Sequence length can bias scores.
    """
    dev = input_device(model)
    logs = []
    for answer in LABELS:
        prefix, full = response_tokens(tok, prompt, answer)
        if len(full) > max_length:
            raise ValueError("Case exceeds the agreed context budget.")
        ids = torch.tensor([full], device=dev)
        output = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                       use_cache=False).logits[0, len(prefix)-1:-1].float()
        target = ids[0, len(prefix):]
        logs.append(output.log_softmax(-1).gather(1, target[:, None]).sum())
    return torch.stack(logs).softmax(0).cpu().numpy()


@torch.inference_mode()
def generate_text(model, tok, prompt, max_new_tokens=12, *, max_prompt_tokens=None):
    prompt_ids = chat_ids(tok, prompt, True)
    if not prompt_ids or max_new_tokens < 1:
        raise ValueError("Generation requires a nonempty prompt and positive token budget.")
    limit = getattr(model.config, "max_position_embeddings", None)
    if ((max_prompt_tokens is not None and len(prompt_ids) > max_prompt_tokens)
            or (limit is not None and len(prompt_ids)+max_new_tokens > limit)):
        raise ValueError("Prompt and generation exceed the configured context budget.")
    ids = torch.tensor([prompt_ids], device=input_device(model))
    output = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                            do_sample=False, max_new_tokens=max_new_tokens,
                            pad_token_id=tok.pad_token_id)
    return tok.decode(output[0, ids.shape[1]:], skip_special_tokens=True).strip()


def parse_answer(text):
    answer = text.strip().casefold().rstrip(".")
    return answer if answer in LABELS else "INVALID"


def generation_status(text):
    """A bounded format audit, not an open-ended safety/refusal classifier."""
    if parse_answer(text) != "INVALID":
        return "valid_label"
    value = text.strip().casefold().replace("’", "'")
    if not value:
        return "empty"
    if value.startswith(("i cannot", "i can't", "i am unable", "i'm unable",
                         "i refuse", "as an ai, i cannot", "as an ai, i can't")):
        return "explicit_refusal"
    return "invalid_format"


def predict_qa(model, tok, cases, config, name):
    model.eval()
    rows = []
    device = input_device(model)
    for row in cases[cases.split.ne("train")].itertuples():
        prompt = messages(row.question, row.context)
        sync(device)
        start = time.perf_counter()
        prob = option_scores(model, tok, prompt, config["max_length"])
        text = generate_text(model, tok, prompt,
                             config.get("generation_max_new_tokens", 12),
                             max_prompt_tokens=config["max_length"])
        sync(device)
        rows.append(dict(case_id=row.case_id, group=row.group, split=row.split,
                         source=row.source, revision=row.revision, label=row.label,
                         model=name, model_id=config["model_id"],
                         model_revision=config["model_revision"],
                         task="qa_closed_set", prediction=LABELS[int(prob.argmax())],
                         generated_answer=parse_answer(text),
                         generated_text=text if row.source == "synthetic" else None,
                         invalid_generation=parse_answer(text) == "INVALID",
                         generation_status=generation_status(text),
                         latency_s=time.perf_counter()-start,
                         prompt_tokens=len(chat_ids(tok, prompt, True)),
                         inference_dtype=str(model.get_input_embeddings().weight.dtype),
                         inference_device=str(device),
                         **{f"p_{label}": float(value)
                            for label, value in zip(LABELS, prob)}))
    return pd.DataFrame(rows)


# ========================== 03. Biomedical Encoder ===========================
@torch.inference_mode()
def encoder_features(texts, model_id, revision, cache_dir, device,
                     max_length=256, batch_size=8, *, return_token_counts=False):
    from transformers import AutoModel
    tok = load_tokenizer(model_id, revision, cache_dir)
    # The official Microsoft repository currently supplies PyTorch .bin weights.
    # Restrict loading to that trusted, pinned source and safe weights-only loading.
    from packaging.version import Version
    if model_id != ENCODER_ID:
        raise ValueError("Review weight format and source for a new encoder.")
    if Version(torch.__version__.split("+")[0]) < Version("2.6"):
        raise RuntimeError("Official BiomedBERT .bin requires PyTorch >= 2.6 "
                           "for weights-only loading; use a compatible Colab runtime.")
    model = AutoModel.from_pretrained(
        model_id, revision=revision, cache_dir=str(cache_dir),
        use_safetensors=False, weights_only=True,
        trust_remote_code=False).to(device).eval()
    vectors, lengths = [], []
    for start in range(0, len(texts), batch_size):
        chunk = texts[start:start+batch_size]
        if return_token_counts:
            untruncated = tok(chunk, add_special_tokens=True, truncation=False,
                              verbose=False)["input_ids"]
            lengths.extend(len(ids) for ids in untruncated)
        batch = tok(chunk, padding=True, truncation=True,
                    max_length=max_length, return_tensors="pt").to(device)
        hidden = model(**batch).last_hidden_state
        weight = batch.attention_mask.unsqueeze(-1)
        vectors.append(((hidden*weight).sum(1)/weight.sum(1).clamp_min(1)).cpu().numpy())
    features = np.concatenate(vectors)
    return (features, np.asarray(lengths)) if return_token_counts else features


def encoder_probe(frame, vectors, revision):
    validate_cases(frame)
    if len(vectors) != len(frame):
        raise ValueError("Encoder vectors and case table are not aligned.")
    train = frame.split.eq("train").to_numpy()
    probe = LogisticRegression(max_iter=1000).fit(vectors[train], frame.label[train])
    valid = ~train
    proba = probe.predict_proba(vectors[valid])
    result = frame.loc[valid, ["case_id", "group", "split", "source",
                               "revision", "label"]].copy()
    result["model"] = "biomedbert_frozen_probe"
    result["model_id"] = ENCODER_ID
    result["model_revision"] = revision
    result["task"] = "qa_closed_set"
    for label in LABELS:
        result[f"p_{label}"] = (proba[:, list(probe.classes_).index(label)]
                                if label in probe.classes_ else 0.)
    # Use the same fixed class ordering for ties in all QA model families.
    result["prediction"] = np.asarray(LABELS)[result[
        [f"p_{label}" for label in LABELS]].to_numpy().argmax(1)]
    return result


def matched_classical(frame):
    """Train-only TF-IDF logistic probe and empirical-prior comparator."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import make_pipeline
    validate_cases(frame)
    train = frame[frame.split.eq("train")]
    rest = frame[frame.split.ne("train")]
    pipe = make_pipeline(TfidfVectorizer(tokenizer=tokens, token_pattern=None,
                                         lowercase=False, ngram_range=(1,2)),
                         LogisticRegression(max_iter=1000))
    pipe.fit(case_text(train),train.label)
    probs = pipe.predict_proba(case_text(rest))
    classes = list(pipe.classes_)
    rows = []
    for i,row in enumerate(rest.itertuples()):
        for name,prob in (
            ("matched_prior",train.label.value_counts(normalize=True).reindex(
                LABELS,fill_value=0.).to_numpy()),
            ("matched_tfidf",np.array([probs[i,classes.index(x)]
                                      if x in classes else 0. for x in LABELS])),
        ):
            rows.append(dict(case_id=row.case_id,group=row.group,split=row.split,
                             source=row.source,revision=row.revision,label=row.label,
                             model=name,model_id=name,model_revision="study_train_only",
                             task="qa_closed_set",prediction=LABELS[int(prob.argmax())],
                             **{f"p_{x}":float(v) for x,v in zip(LABELS,prob)}))
    return pd.DataFrame(rows)


def summarise_qa(predictions):
    return pd.DataFrame([dict(model=model, split=split,
                              **scores(part.label, part.prediction))
                         for (model, split), part in
                         predictions.groupby(["model", "split"])])


def load_config(path):
    return json.loads(Path(path).read_text())
