# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Explicit pretrained multimodal processing, training and adapter recovery.

Optional dependencies are imported only when a pretrained branch is called.
"""

from __future__ import annotations

import gc
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image

MODEL_ID = "HuggingFaceTB/SmolVLM-500M-Instruct"
REVISION = "a7da5b986cb59b408707209984f360a5f4ad7e47"


def pil_image(x):
    a = np.asarray(x)
    if (
        a.ndim != 3
        or a.shape[0] not in (1, 3)
        or not np.isfinite(a).all()
        or a.min() < 0
        or a.max() > 1
    ):
        raise ValueError("Expected CHW image in [0,1]")
    return Image.fromarray(np.uint8(np.moveaxis(a, 0, -1) * 255).squeeze()).convert("RGB")


def messages(question, answer=None):
    m = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
    if answer is not None:
        m.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return m


def load_pretrained(cache, mode="frozen", revision=REVISION):
    """Load pinned safe weights. Optional GPU-only LoRA/QLoRA/full SFT."""
    from transformers import AutoProcessor, AutoModelForImageTextToText, BitsAndBytesConfig

    if mode not in {"frozen", "connector", "lora", "qlora", "full"}:
        raise ValueError("Unknown adaptation mode")
    if len(revision) != 40:
        raise ValueError("Require immutable checkpoint revision")
    cuda = torch.cuda.is_available()
    if mode != "frozen" and not cuda:
        raise RuntimeError("Pretrained adaptation requires a supported GPU")
    dtype = (
        torch.bfloat16
        if cuda and torch.cuda.is_bf16_supported()
        else torch.float16
        if cuda and mode in {"frozen", "qlora", "lora"}
        else torch.float32
    )
    kwargs = dict(
        revision=revision,
        cache_dir=str(cache),
        trust_remote_code=False,
        use_safetensors=True,
        torch_dtype=dtype,
    )
    if mode == "qlora":
        kwargs.update(
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            ),
            device_map={"": 0},
        )
    proc = AutoProcessor.from_pretrained(
        MODEL_ID, revision=revision, cache_dir=str(cache), trust_remote_code=False
    )
    proc.tokenizer.padding_side = "right"
    model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, **kwargs)
    if mode != "qlora":
        model.to("cuda" if cuda else "cpu")
    model.requires_grad_(mode == "full")
    if mode == "connector":
        hits = [m for n, m in model.named_modules() if n.endswith("connector")]
        if len(hits) != 1:
            raise RuntimeError("Unexpected visual connector architecture")
        hits[0].requires_grad_(True)
    if mode in {"lora", "qlora"}:
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

        if mode == "qlora":
            check_4bit(model)
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
        targets = [
            n
            for n, m in model.named_modules()
            if "text_model" in n and n.endswith(("q_proj", "v_proj"))
        ]
        if not targets:
            raise RuntimeError("No verified language attention targets")
        model = get_peft_model(
            model,
            LoraConfig(
                r=8,
                lora_alpha=16,
                lora_dropout=0.05,
                target_modules=targets,
                bias="none",
                task_type="CAUSAL_LM",
            ),
        )
    if mode == "frozen":
        model.eval()
    return proc, model


def check_4bit(model):
    from bitsandbytes.nn import Linear4bit, Params4bit

    layers = [m for m in model.modules() if isinstance(m, Linear4bit)]
    if not layers or not getattr(model, "is_loaded_in_4bit", False):
        raise RuntimeError("No actual 4-bit weights")
    for m in layers:
        if (
            not isinstance(m.weight, Params4bit)
            or m.weight.quant_state is None
            or m.weight.requires_grad
        ):
            raise RuntimeError("Uninitialised or trainable quantised base")
    cfg = model.config.quantization_config
    q = cfg if isinstance(cfg, dict) else cfg.to_dict()
    if q.get("bnb_4bit_quant_type") != "nf4" or not q.get("bnb_4bit_use_double_quant"):
        raise RuntimeError("Quantisation configuration mismatch")
    return len(layers)


def encode(proc, image, question, answer=None, budget=2048):
    """Compare actual processed prefix/full IDs, including image expansion.

    A single image and turn are intentionally supported; fail closed if the
    processor does not preserve the prompt token prefix. Never truncate labels.
    """

    def process(m, gen):
        t = proc.apply_chat_template(m, add_generation_prompt=gen, tokenize=False)
        return proc(text=t, images=[pil_image(image)], return_tensors="pt", truncation=False)

    prefix = process(messages(question), True)
    batch = prefix if answer is None else process(messages(question, answer), False)
    ids = batch["input_ids"]
    p = prefix["input_ids"]
    length = p.shape[1]
    if ids.shape[1] > budget:
        raise ValueError("Visual + language token budget exceeded")
    if "pixel_values" not in batch:
        raise ValueError("Missing actual pixel values")
    if answer is not None:
        if ids.shape[1] <= length or not torch.equal(ids[:, :length], p):
            raise ValueError("Assistant boundary differs after multimodal processing")
        for key in ("pixel_values", "pixel_attention_mask"):
            if key in prefix and (
                key not in batch or not torch.equal(prefix[key], batch[key])
            ):
                raise ValueError("Image processor changed between prompt and target")
        labels = ids.clone()
        labels[:, :length] = -100
        labels[~batch["attention_mask"].bool()] = -100
        image_token = proc.tokenizer.convert_tokens_to_ids("<image>")
        labels[ids == image_token] = -100
        if not labels[:, 1:].ne(-100).any():
            raise ValueError("No assistant targets")
        batch["labels"] = labels
    return batch, length


def to_device(batch, model):
    device = next(model.parameters()).device
    dtype = next(p.dtype for p in model.parameters() if p.is_floating_point())
    return {
        k: v.to(device=device, dtype=dtype if v.is_floating_point() else v.dtype)
        for k, v in batch.items()
    }


@torch.no_grad()
def generate(proc, model, image, question, max_new=12, budget=2048):
    model.eval()
    batch, n = encode(proc, image, question, budget=budget)
    if next(model.parameters()).is_cuda:
        torch.cuda.synchronize()
    start = time.perf_counter()
    out = model.generate(**to_device(batch, model), max_new_tokens=max_new, do_sample=False)
    if next(model.parameters()).is_cuda:
        torch.cuda.synchronize()
    return (
        proc.batch_decode(out[:, n:], skip_special_tokens=True)[0].strip(),
        time.perf_counter() - start,
        n,
    )


def train_adapter(proc, model, records, images, run_dir, epochs=1, lr=1e-4, budget=2048):
    """Small genuine batch-one optimisation; select solely by validation NLL.

    Caller chooses training size; no hidden dataset downloads or evaluation.
    Save only current selected trainable parameters using safetensors.
    """
    from safetensors.torch import save_file, load_file

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=False)
    train = records[records.split == "train"]
    val = records[records.split == "validation"]
    if train.empty or val.empty or set(train.group_id) & set(val.group_id):
        raise ValueError("Invalid fit roles")
    named = {n: p for n, p in model.named_parameters() if p.requires_grad}
    if not named:
        raise ValueError("No trainable parameters")
    opt = torch.optim.AdamW(named.values(), lr=lr)
    best = float("inf")
    history = []

    def loss(row):
        b, _ = encode(proc, images[int(row.image_index)], row.prompt, row.response, budget)
        labels = b["labels"]
        n = int(labels[:, 1:].ne(-100).sum())
        out = model(**to_device(b, model))
        return out.loss, n

    for epoch in range(epochs):
        model.train()
        total = count = 0
        for row in train.sample(frac=1, random_state=42 + epoch).itertuples():
            opt.zero_grad()
            l, n = loss(row)
            if not torch.isfinite(l):
                raise RuntimeError("Non-finite training loss")
            l.backward()
            if not any(
                p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
                for p in named.values()
            ):
                raise RuntimeError("No nonzero trainable gradient")
            if any(p.grad is not None for p in model.parameters() if not p.requires_grad):
                raise RuntimeError("Frozen gradient")
            torch.nn.utils.clip_grad_norm_(named.values(), 1.0, error_if_nonfinite=True)
            opt.step()
            total += l.item() * n
            count += n
        model.eval()
        v = vn = 0
        with torch.no_grad():
            for row in val.itertuples():
                l, n = loss(row)
                v += l.item() * n
                vn += n
        value = v / vn
        history.append(dict(epoch=epoch + 1, train_nll=total / count, validation_nll=value))
        if np.isfinite(value) and value < best:
            best = value
            save_file(
                {n: p.detach().cpu().contiguous().clone() for n, p in named.items()},
                str(run_dir / "selected.safetensors"),
            )
    if not np.isfinite(best):
        raise RuntimeError("No selected validation checkpoint")
    state = load_file(str(run_dir / "selected.safetensors"))
    if set(state) != set(named):
        raise ValueError("Checkpoint parameter roster mismatch")
    with torch.no_grad():
        for n, p in named.items():
            p.copy_(state[n].to(p))
    proc.save_pretrained(run_dir / "processor")
    return history


# ======================= 02. Public VQA Data Interface ========================
VQA_RAD_ID = "flaviagiammarino/vqa-rad"
VQA_RAD_REVISION = "bcf91e7654fb9d51c8ab6a5b82cacf3fafd2fae9"


def public_vqa(cache, revision=VQA_RAD_REVISION, seed=42, max_per_split=None):
    """Load an explicit CC0-listed VQA-RAD derivative in a permitted runtime.

    The derivative has no patient IDs and official train/test images overlap.
    Re-group ALL records by identical or near-identical visual content before
    a custom split. Perceptual hashing is a conservative approximate audit,
    not proof of patient independence. Original partition remains provenance.
    No data or record-level predictions are exported to the shared stage ZIP.
    """
    from datasets import load_dataset
    from vision_language_tokens import grouped_split
    import hashlib

    if len(revision) != 40:
        raise ValueError("Pin an immutable dataset revision")
    ds = load_dataset(VQA_RAD_ID, revision=revision, cache_dir=str(cache))
    rows = []
    images = []
    hashes = []
    exact = {}
    seen = set()
    for source_split in ["train", "test"]:
        for i, row in enumerate(ds[source_split]):
            im = row["image"].convert("RGB")
            raw = hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()
            q = str(row["question"]).strip()
            a = str(row["answer"]).strip()
            if not q or not a:
                continue
            triplet = (raw, q.lower(), a.lower())
            if triplet in seen:
                continue
            seen.add(triplet)
            if raw not in exact:
                exact[raw] = len(images)
                images.append(np.moveaxis(np.array(im, dtype=np.float32) / 255, 2, 0))
                small = np.asarray(im.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
                hashes.append((small[:, 1:] > small[:, :-1]).ravel())
            rows.append(
                dict(
                    case_id=f"{source_split}:{i}",
                    image_index=exact[raw],
                    digest=raw,
                    prompt=q,
                    response=a,
                    source_split=source_split,
                )
            )
    # Union-find transitive components of dHash Hamming distance <= 4.
    parents = list(range(len(images)))

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for i, h in enumerate(hashes):
        for j in range(i):
            if np.count_nonzero(h != hashes[j]) <= 4:
                parents[find(i)] = find(j)
    f = pd.DataFrame(rows)
    f["group_id"] = [f"visual-group-{find(i)}" for i in f.image_index]
    # Split distinct image IDs, then assign all repeated questions by image group.
    unique = f.drop_duplicates("digest")[["digest", "group_id"]].rename(
        columns={"digest": "image_id"}
    )
    unique["digest"] = unique.image_id
    unique = grouped_split(unique, seed)
    f = f.merge(unique[["digest", "split"]], on="digest", validate="many_to_one")
    f["answer_type"] = np.where(f.response.str.lower().isin(["yes", "no"]), "closed", "open")
    if max_per_split is not None:
        f = pd.concat(
            [
                g.sample(min(len(g), max_per_split), random_state=seed)
                for _, g in f.groupby("split")
            ],
            ignore_index=True,
        )
    if f.groupby("group_id").split.nunique().max() != 1:
        raise ValueError("Visual group leakage")
    return f, images


def recover_trainable(cache, mode, revision, run_dir):
    """Restore exact trainable names/shapes into a freshly loaded pinned base."""
    from safetensors.torch import load_file
    from transformers import AutoProcessor

    run_dir = Path(run_dir)
    proc, model = load_pretrained(cache, mode, revision)
    stored = AutoProcessor.from_pretrained(
        run_dir / "processor", local_files_only=True, trust_remote_code=False
    )
    if (
        stored.tokenizer.get_vocab() != proc.tokenizer.get_vocab()
        or stored.chat_template != proc.chat_template
    ):
        raise ValueError("Processor/tokenizer differs from pinned base")
    state = load_file(str(run_dir / "selected.safetensors"))
    named = {n: p for n, p in model.named_parameters() if p.requires_grad}
    if set(state) != set(named):
        raise ValueError("Wrong checkpoint mode or parameter roster")
    with torch.no_grad():
        for n, p in named.items():
            if state[n].shape != p.shape:
                raise ValueError("Checkpoint parameter shape mismatch")
            p.copy_(state[n].to(p))
    model.eval()
    return stored, model


# =========================== 03. Matched Synthetic Branch ===========================
def evaluate_pretrained_branch(
    cache,
    run_root,
    mode,
    revision,
    rows,
    frame,
    images,
    *,
    epochs,
    budget,
    seed,
    verify_fresh_reload,
):
    """Fit an optional adaptation and score only completed matched/control cases."""
    from vision_language_tokens import wrong_images
    from vlm_evaluation import answer_status

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    proc, model = load_pretrained(cache, mode, revision)
    try:
        run_dir = run_root / mode if mode != "frozen" else None
        history = (
            train_adapter(proc, model, rows, images, run_dir, epochs=epochs, budget=budget)
            if run_dir is not None
            else []
        )
        predictions = []
        for split in ("validation", "test"):
            for region in ("left", "right"):
                subset = rows[rows.split.eq(split) & rows.question.eq(region)].reset_index(
                    drop=True
                )
                if subset.empty:
                    raise ValueError(f"Missing {split} {region} references.")
                control = wrong_images(frame.iloc[subset.image_index], region)
                for row, wrong in zip(subset.itertuples(), control):
                    for condition, index in (
                        ("matched", row.image_index),
                        ("wrong_image", subset.iloc[wrong].image_index),
                    ):
                        raw, seconds, count = generate(
                            proc, model, images[index], row.prompt, budget=budget
                        )
                        status, label = answer_status(raw)
                        predictions.append(
                            dict(
                                case_id=row.case_id,
                                group_id=row.group_id,
                                split=split,
                                question=region,
                                reference=row.answer,
                                model=mode,
                                condition=condition,
                                status=status,
                                prediction=label,
                                generated=raw,
                                model_id=MODEL_ID,
                                revision=revision,
                                input_tokens=count,
                                seconds=seconds,
                            )
                        )
        cuda = torch.cuda.is_available()
        resource = dict(
            model=mode,
            trainable_storage_elements=sum(
                p.numel() for p in model.parameters() if p.requires_grad
            ),
            parameter_storage_elements=sum(p.numel() for p in model.parameters()),
            dtype=str(next(model.parameters()).dtype),
            quantised_4bit_layers=check_4bit(model) if mode == "qlora" else 0,
            peak_allocated_bytes=torch.cuda.max_memory_allocated() if cuda else None,
            peak_reserved_bytes=torch.cuda.max_memory_reserved() if cuda else None,
        )
        artefact = dict(
            status="completed",
            revision=revision,
            checkpoint=str(run_dir / "selected.safetensors") if run_dir is not None else None,
            processor=str(run_dir / "processor") if run_dir is not None else None,
            selected_epoch=min(history, key=lambda row: row["validation_nll"])["epoch"]
            if history
            else None,
        )
        if verify_fresh_reload and run_dir is not None:
            example = rows[rows.split.eq("validation")].iloc[0]
            prior = generate(
                proc, model, images[example.image_index], example.prompt, budget=budget
            )[0]
            model = proc = None
            gc.collect()
            if cuda:
                torch.cuda.empty_cache()
            proc, model = recover_trainable(cache, mode, revision, run_dir)
            restored = generate(
                proc, model, images[example.image_index], example.prompt, budget=budget
            )[0]
            if prior != restored:
                raise RuntimeError("Fresh reload generated answer differs.")
            artefact["fresh_reload"] = "matched_validation_example"
        return pd.DataFrame(predictions), history, resource, artefact
    finally:
        model = proc = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
