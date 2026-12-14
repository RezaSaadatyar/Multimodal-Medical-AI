# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Verified response-only labels and shared supervised training routine."""
from __future__ import annotations

import gc
import json
import math
import random
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from medical_lm import (chat_ids, input_device, load_decoder, messages, predict_qa,
                        sync, verify_tokenizer_config)
from text_processing import validate_cases


# ============================ 01. Assistant Labels ===========================
def encode_chat(tok, conversation, max_length):
    """Single or multi-turn labels from verified incremental template prefixes.

    The assistant completion and its template terminator are supervised.
    System/user/assistant role markers and padding are excluded.
    """
    full = chat_ids(tok, conversation)
    labels = [-100] * len(full)
    for i, message in enumerate(conversation):
        if message["role"] != "assistant":
            continue
        prefix = chat_ids(tok, conversation[:i], True)
        turn = chat_ids(tok, conversation[:i+1])
        if full[:len(turn)] != turn or turn[:len(prefix)] != prefix:
            raise ValueError("Non-prefix-compatible chat template.")
        if len(turn) <= len(prefix):
            raise ValueError("Empty assistant target.")
        labels[len(prefix):len(turn)] = turn[len(prefix):]
    if len(full) > max_length:
        raise ValueError("Overlong instruction; no silent target truncation.")
    if not any(x != -100 for x in labels[1:]):
        raise ValueError("No shifted assistant targets.")
    return {"input_ids": full, "labels": labels}


def collate(examples, pad_id):
    length = max(len(x["input_ids"]) for x in examples)
    ids, labels, valid = [], [], []
    for item in examples:
        n = len(item["input_ids"])
        pad = length-n
        ids.append(item["input_ids"] + [pad_id]*pad)
        labels.append(item["labels"] + [-100]*pad)
        valid.append([1]*n + [0]*pad)
    return {k: torch.tensor(v, dtype=torch.long) for k, v in
            (("input_ids", ids), ("labels", labels), ("attention_mask", valid))}


def instruction_records(cases, tok, max_length):
    """References are separate from the inference prompt."""
    validate_cases(cases)
    rows = []
    for r in cases.itertuples():
        prompt = messages(r.question, r.context)
        chat = prompt + [{"role": "assistant", "content": r.label}]
        encoded = encode_chat(tok, chat, max_length)
        rows.append(dict(case_id=r.case_id, group=r.group, split=r.split,
                         source=r.source, revision=r.revision, label=r.label,
                         question=r.question, context=r.context,
                         messages_json=json.dumps(chat),
                         input_ids_json=json.dumps(encoded["input_ids"]),
                         labels_json=json.dumps(encoded["labels"])))
    return pd.DataFrame(rows)


def restore_records(table, tok, max_length):
    """Recompute tokenisation and verify saved arrays against the same revision."""
    validate_cases(table)
    result = {}
    for split, part in table.groupby("split"):
        examples = []
        for r in part.itertuples():
            chat = json.loads(r.messages_json)
            if chat != messages(r.question, r.context) + [
                    {"role": "assistant", "content": r.label}]:
                raise ValueError("Instruction and reference mismatch.")
            item = encode_chat(tok, chat, max_length)
            if (item["input_ids"] != json.loads(r.input_ids_json) or
                    item["labels"] != json.loads(r.labels_json)):
                raise ValueError("Tokenizer/template differs from producing stage.")
            examples.append(item)
        result[split] = examples
    return result


def verify_case_contract(cases, config):
    keys = ["case_id", "group", "split", "label", "source", "revision"]
    actual = cases[keys].sort_values("case_id").reset_index(drop=True)
    expected = pd.DataFrame(config["eligible_cases"])[keys].sort_values(
        "case_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False)


# ============================ 02. Training Objective =========================
def shifted_loss(logits, labels):
    target = labels[:, 1:]
    count = int(target.ne(-100).sum())
    if not count:
        raise ValueError("Batch has no assistant targets.")
    loss = torch.nn.functional.cross_entropy(
        logits[:, :-1].float().reshape(-1, logits.shape[-1]), target.reshape(-1),
        ignore_index=-100, reduction="sum")
    return loss / count, count


def batch_loss(model, batch):
    """HF causal model shifts labels internally; do not shift before its call."""
    count = int(batch["labels"][:, 1:].ne(-100).sum())
    if not count:
        raise ValueError("Empty target batch.")
    output = model(**batch, use_cache=False)
    return output.loss, count


def evaluate_nll(model, loader):
    model.eval()
    total, count = 0., 0
    with torch.no_grad():
        for batch in loader:
            batch = {k:v.to(input_device(model)) for k,v in batch.items()}
            loss, n = batch_loss(model, batch)
            total += loss.item()*n
            count += n
    if not count:
        raise ValueError("Empty validation target.")
    return total/count


def train_model(model, tok, records, checkpoint, *, epochs=2, lr=2e-5,
                accumulation=4, seed=42, batch_size=1):
    """Accumulate token-summed gradients and normalise by valid target count.

    Validation NLL selects the checkpoint. Test never enters optimisation.
    Checkpoint uses the model's supported safe format (full or adapter-only).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    checkpoint = Path(checkpoint)
    checkpoint.mkdir(parents=True, exist_ok=True)
    if any(checkpoint.iterdir()):
        raise ValueError("Select a fresh checkpoint directory for this training run.")
    if epochs < 1 or accumulation < 1 or batch_size < 1 or lr <= 0:
        raise ValueError("Invalid training schedule.")
    device = input_device(model)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(records["train"], batch_size=batch_size, shuffle=True,
                        generator=generator, collate_fn=lambda x: collate(x,tok.pad_token_id))
    validation = DataLoader(records["validation"], batch_size=batch_size,
                            collate_fn=lambda x: collate(x,tok.pad_token_id))
    if not len(loader) or not len(validation):
        raise ValueError("Need training and validation instructions.")
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("No trainable parameters.")
    optimiser = torch.optim.AdamW(params, lr=lr, foreach=False)
    best = float("inf")
    history = []
    sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    tokens_seen, input_tokens_seen = 0, 0
    for epoch in range(epochs):
        model.train()
        optimiser.zero_grad(set_to_none=True)
        total, count, window = 0., 0, 0
        for step,batch in enumerate(loader,1):
            batch = {k:v.to(device) for k,v in batch.items()}
            loss,n = batch_loss(model,batch)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite assistant loss.")
            (loss*n).backward()
            count += n
            window += n
            total += loss.item()*n
            input_tokens_seen += int(batch["attention_mask"].sum())
            if step % accumulation == 0 or step == len(loader):
                for param in params:
                    if param.grad is not None:
                        param.grad.div_(window)
                grad = torch.nn.utils.clip_grad_norm_(params, 1.)
                if not torch.isfinite(grad):
                    raise FloatingPointError("Non-finite gradient.")
                optimiser.step()
                optimiser.zero_grad(set_to_none=True)
                window = 0
        tokens_seen += count
        val = evaluate_nll(model, validation)
        if not math.isfinite(val):
            raise FloatingPointError("Non-finite validation loss.")
        history.append(dict(epoch=epoch+1, train_nll=total/count,
                            validation_nll=val, train_target_tokens=count))
        if val < best:
            best = val
            model.save_pretrained(checkpoint, safe_serialization=True)
            tok.save_pretrained(checkpoint)
    if not math.isfinite(best):
        raise FloatingPointError("No finite validation checkpoint.")
    sync(device)
    elapsed = time.perf_counter()-start
    resource = dict(epochs=epochs, learning_rate=lr, accumulation=accumulation,
                    batch_size=batch_size, effective_batch_size=batch_size*accumulation,
                    trainable=sum(p.numel() for p in params),
                    parameter_elements=sum(p.numel() for p in model.parameters()),
                    train_target_tokens=tokens_seen, train_input_tokens=input_tokens_seen,
                    elapsed_s=elapsed, target_tokens_per_wall_second=tokens_seen/elapsed,
                    device=str(device), hardware=(torch.cuda.get_device_name(device)
                                                  if device.type=="cuda" else "CPU"),
                    peak_allocated_bytes=(torch.cuda.max_memory_allocated(device)
                                          if device.type=="cuda" else None),
                    peak_reserved_bytes=(torch.cuda.max_memory_reserved(device)
                                         if device.type=="cuda" else None),
                    selected_validation_nll=best,
                    selected_epoch=min(history, key=lambda row: row["validation_nll"])["epoch"])
    return pd.DataFrame(history), resource


# ================== 03. Full SFT and Selected Checkpoint Reload =================
def fit_full_sft(config, tok, records, table, cache, device, checkpoint, *,
                 epochs, learning_rate, accumulation, batch_size):
    """Train all model parameters and evaluate the selected saved checkpoint."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(config["seed"])
    model = load_decoder(config["model_id"], config["model_revision"], cache, device)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    if not all(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("Full SFT requires every model parameter to be trainable.")
    history, resource = train_model(
        model, tok, records, checkpoint, epochs=epochs, lr=learning_rate,
        accumulation=accumulation, batch_size=batch_size, seed=config["seed"])
    del model
    gc.collect()
    torch.cuda.empty_cache()

    tuned_tok = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, trust_remote_code=False, use_safetensors=True).to(device)
    verify_tokenizer_config(tuned_tok, config)
    restore_records(table, tuned_tok, config["max_length"])
    predictions = predict_qa(model, tuned_tok, table, config, "full_sft")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return predictions, history, resource
