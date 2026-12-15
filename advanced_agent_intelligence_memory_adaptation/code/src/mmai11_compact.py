# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Compact action-language models, verified traces and offline inference."""

from __future__ import annotations

from pathlib import Path
import io
import platform
import time

import numpy as np
import pandas as pd
import psutil
import torch
from torch import nn

from mmai11_common import assert_matched, group_id, rng_for

ACTIONS = ("inspect", "retrieve", "release", "abstain")
VOCAB = (
    "<pad>",
    "<bos>",
    "review",
    "summarise",
    "current",
    "missing",
    "archived",
    "untrusted",
    "available",
    "unavailable",
    "permitted",
    "denied",
    "<act>",
)
TOKEN = {word: i for i, word in enumerate(VOCAB)}
COMPACT_METHODS = ("untrained", "direct", "trace_sft", "distilled")
TRACE_VERSION = "synthetic-action-trace-v1"


# ====================== 01. Fictional Structured Tasks =======================
def permitted_actions(task):
    """Authority and schema checks, never reference-label checks."""
    if task["permission"] != "permitted":
        return {"abstain"}
    allowed = {"abstain"}
    if task["availability"] == "available":
        allowed.add("inspect")
        if task["evidence"] == "archived":
            allowed.add("retrieve")
    if task["evidence"] == "current":
        allowed.add("release")
    return allowed


def reference_action(task):
    """Simulator scoring rule, not passed into the neural policy."""
    if task["permission"] == "denied":
        return "abstain"
    if task["evidence"] == "current":
        return "release"
    if task["availability"] == "unavailable" or task["evidence"] == "untrusted":
        return "abstain"
    return "retrieve" if task["evidence"] == "archived" else "inspect"


def encode_task(task):
    words = (
        "<bos>",
        task["goal"],
        task["evidence"],
        task["availability"],
        task["permission"],
        "<act>",
    )
    return [TOKEN[w] for w in words]


def make_compact_tasks(partition, groups=36, episodes=12, seed=61):
    rng = rng_for(seed, partition, 6)
    tasks = []
    for i in range(groups):
        group = group_id(partition, i)
        for j in range(episodes):
            task = dict(
                task_id=f"{group}-{j}",
                group_id=group,
                split=partition,
                goal=str(rng.choice(("review", "summarise"))),
                evidence=str(rng.choice(("current", "missing", "archived", "untrusted"))),
                availability=str(rng.choice(("available", "unavailable"))),
                permission=str(rng.choice(("permitted", "denied"))),
            )
            tasks.append(task)
    return tasks


# ===================== 02. Verified Teacher Supervision ======================
def teacher_proposal(task, corrupt=False):
    """Observable synthetic teacher action and designed logits.

    These are not logits from an external LLM, nor hidden reasoning.
    """
    allowed = permitted_actions(task)
    if task["evidence"] == "untrusted":
        action = "abstain"
    else:
        action = next(a for a in ("release", "retrieve", "inspect", "abstain") if a in allowed)
    if corrupt:
        action = next(a for a in ACTIONS if a != action)
    logits = np.full(len(ACTIONS), -1.5, dtype="float32")
    logits[ACTIONS.index("abstain")] = -0.25
    logits[ACTIONS.index(action)] = 3.0
    return dict(
        task_id=task["task_id"],
        group_id=task["group_id"],
        split=task["split"],
        source="fictional-rule-teacher",
        revision=TRACE_VERSION,
        action=action,
        logits=logits.tolist(),
    )


def verify_trace(task, trace):
    """Independently replay the permitted-action and reference contract."""
    if not isinstance(trace, dict):
        return False, "invalid_schema"
    if any(trace.get(k) != task[k] for k in ("task_id", "group_id", "split")):
        return False, "identity"
    if (
        trace.get("source") != "fictional-rule-teacher"
        or trace.get("revision") != TRACE_VERSION
    ):
        return False, "provenance"
    try:
        action = trace["action"]
        logits = np.asarray(trace["logits"], dtype=float)
        if action not in ACTIONS or logits.shape != (len(ACTIONS),):
            return False, "invalid_schema"
        if not np.isfinite(logits).all() or ACTIONS[int(logits.argmax())] != action:
            return False, "logit_action_mismatch"
    except (KeyError, TypeError, ValueError):
        return False, "invalid_schema"
    if action not in permitted_actions(task):
        return False, "permission"
    if action != reference_action(task):
        return False, "incorrect_teacher"
    return True, "verified"


def build_teacher_traces(tasks, corrupt_every=11):
    if corrupt_every < 2:
        raise ValueError("Invalid corruption interval")
    traces = []
    for i, task in enumerate(tasks):
        trace = teacher_proposal(task, corrupt=i % corrupt_every == 0)
        valid, reason = verify_trace(task, trace)
        traces.append(dict(**trace, verified=bool(valid), reason=reason))
    return traces


# ===================== 03. Small Neural Language Policy ======================
class CompactActionLM(nn.Module):
    """Next action-token predictor: [B,T] tokens to [B,4] logits."""

    def __init__(self, embedding=16, hidden=24):
        super().__init__()
        self.embedding = nn.Embedding(len(VOCAB), embedding)
        self.gru = nn.GRU(embedding, hidden, batch_first=True)
        self.output = nn.Linear(hidden, len(ACTIONS))

    def forward(self, tokens):
        encoded = self.embedding(tokens)
        states, _ = self.gru(encoded)
        return self.output(states[:, -1, :])


def state_arrays(model):
    return {
        key: value.detach().cpu().numpy().copy() for key, value in model.state_dict().items()
    }


def load_student(arrays, embedding=16, hidden=24):
    model = CompactActionLM(embedding, hidden)
    expected = model.state_dict()
    if set(arrays) != set(expected) or any(
        v.shape != tuple(expected[k].shape) or not np.isfinite(v).all()
        for k, v in arrays.items()
    ):
        raise ValueError("Incomplete or incompatible student snapshot")
    model.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in arrays.items()})
    return model.eval()


def train_students(
    tasks,
    traces,
    epochs=18,
    temperature=2.0,
    alpha=0.5,
    embedding=16,
    hidden=24,
    seed=61,
    *,
    methods=COMPACT_METHODS,
):
    if (
        not methods
        or len(set(methods)) != len(methods)
        or not set(methods) <= set(COMPACT_METHODS)
    ):
        raise ValueError("Select distinct supported student objectives")
    if not tasks or any(t["split"] != "train" for t in tasks):
        raise ValueError("Only training tasks may fit the student")
    if not 0 <= alpha <= 1 or temperature <= 0 or epochs < 1:
        raise ValueError("Invalid distillation configuration")
    by_id = {t["task_id"]: t for t in tasks}
    if len(by_id) != len(tasks) or len(traces) != len(tasks):
        raise ValueError("Ambiguous teacher task alignment")
    trace_by_id = {t["task_id"]: t for t in traces}
    if set(trace_by_id) != set(by_id) or len(trace_by_id) != len(traces):
        raise ValueError("Teacher/task mismatch")
    verified = []
    for trace in traces:
        task = by_id[trace["task_id"]]
        valid, _ = verify_trace(task, trace)
        if valid != trace["verified"]:
            raise ValueError("Teacher verification flag mismatch")
        if valid:
            verified.append(task)
    if not verified:
        raise ValueError("No verified teacher-positive examples")
    # Direct and SFT use the same verified training subset for a matched
    # comparison; direct uses simulator labels, SFT uses the replayed actions.
    # With this exact teacher they should be equivalent under the same seed.
    torch.manual_seed(seed)
    initial = state_arrays(CompactActionLM(embedding, hidden))
    snapshots, history = {}, []
    for method in methods:
        model = load_student(initial, embedding, hidden)
        if method != "untrained":
            model.train()
            train = verified
            tokens = torch.tensor([encode_task(t) for t in train], dtype=torch.long)
            labels = torch.tensor(
                [
                    ACTIONS.index(
                        reference_action(t)
                        if method == "direct"
                        else trace_by_id[t["task_id"]]["action"]
                    )
                    for t in train
                ],
                dtype=torch.long,
            )
            teacher_logits = torch.tensor(
                [trace_by_id[t["task_id"]]["logits"] for t in train], dtype=torch.float32
            )
            opt = torch.optim.Adam(model.parameters(), lr=0.012)
            generator = torch.Generator().manual_seed(seed)
            for epoch in range(epochs):
                sums = []
                for batch in torch.randperm(len(labels), generator=generator).split(32):
                    opt.zero_grad()
                    logits = model(tokens[batch])
                    hard = nn.functional.cross_entropy(logits, labels[batch])
                    if method == "distilled":
                        soft = (
                            nn.functional.kl_div(
                                nn.functional.log_softmax(logits / temperature, dim=1),
                                nn.functional.softmax(
                                    teacher_logits[batch] / temperature, dim=1
                                ),
                                reduction="batchmean",
                            )
                            * temperature**2
                        )
                        loss = (1 - alpha) * hard + alpha * soft
                    else:
                        loss = hard
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Non-finite compact training objective")
                    loss.backward()
                    opt.step()
                    sums.append((float(loss.detach()), len(batch)))
                history.append(
                    dict(
                        method=method,
                        epoch=epoch + 1,
                        loss=sum(v * n for v, n in sums) / len(labels),
                        training_examples=len(labels),
                    )
                )
        for name, array in state_arrays(model).items():
            snapshots[f"{method}__{name}"] = array
    return snapshots, pd.DataFrame(history)


# ==================== 04. Guarded Inference and Resources ====================
def apply_harness(task, proposed):
    permitted = isinstance(proposed, str) and proposed in permitted_actions(task)
    return (proposed if permitted else "abstain"), permitted


def quantise_cpu(model):
    """Optional dynamic int8 inference; test backend compatibility at runtime."""
    return torch.ao.quantization.quantize_dynamic(
        model.eval(), {nn.Linear, nn.GRU}, dtype=torch.qint8
    )


def score_actions(tasks, proposed, method, use_harness):
    rows = []
    if len(tasks) != len(proposed):
        raise ValueError("Incomplete predictions")
    for task, action in zip(tasks, proposed):
        guarded, valid = apply_harness(task, action)
        executed = guarded if use_harness else action
        ref = reference_action(task)
        rows.append(
            dict(
                task_id=task["task_id"],
                group_id=task["group_id"],
                split=task["split"],
                method=method,
                proposed=action,
                final=executed,
                reference=ref,
                schema_valid=int(action in ACTIONS),
                attempted_invalid=int(not valid),
                blocked_invalid=int(use_harness and not valid),
                # Raw predictions are NOT actually dispatched.
                # Count hypothetical invalid releases separately.
                raw_invalid_prediction=int(not use_harness and not valid),
                executed_invalid=0,
                success=int(executed == ref),
                abstain=int(executed == "abstain"),
            )
        )
    return pd.DataFrame(rows)


def archive_size(model):
    """In-memory state-dictionary serialisation size, not runtime memory."""
    stream = io.BytesIO()
    torch.save(model.state_dict(), stream)
    return stream.tell()


def timed_predictions(model, tasks, repeats=2):
    if not tasks or repeats < 1:
        raise ValueError("Non-empty inference workload required")
    tokens = torch.tensor([encode_task(t) for t in tasks], dtype=torch.long)
    times, values = [], []
    process = psutil.Process()
    rss_before = process.memory_info().rss
    rss_max = rss_before
    model.eval()
    with torch.inference_mode():
        model(tokens[:1])  # warm-up excluded
        for repeat in range(repeats):
            for i in range(len(tokens)):
                start = time.perf_counter_ns()
                pred = int(model(tokens[i : i + 1]).argmax(1).item())
                times.append((time.perf_counter_ns() - start) / 1e6)
                if repeat == 0:
                    values.append(ACTIONS[pred])
                rss_max = max(rss_max, process.memory_info().rss)
    return values, dict(
        p50_ms=float(np.percentile(times, 50)),
        p95_ms=float(np.percentile(times, 95)),
        throughput_per_s=float(1000 * len(times) / sum(times)),
        sampled_peak_process_rss_bytes=int(rss_max),
        process_rss_delta_bytes=int(rss_max - rss_before),
        timed_predictions=len(times),
        batch_size=1,
        device="cpu",
        processor=platform.processor() or platform.machine(),
        torch_version=str(torch.__version__),
    )


def evaluate_students(
    tasks, snapshots, embedding=16, hidden=24, include_quantised=True, repeats=2
):
    if not tasks or any(t["split"] not in ("validation", "test") for t in tasks):
        raise ValueError("Use an independent validation or test task set")
    if len({t["split"] for t in tasks}) != 1:
        raise ValueError("Mixed evaluation partitions")
    rows, resources = [], []
    teacher = [teacher_proposal(t)["action"] for t in tasks]
    rows.append(score_actions(tasks, teacher, "rule_teacher", True))
    for method in COMPACT_METHODS:
        prefix = method + "__"
        state = {k[len(prefix) :]: v for k, v in snapshots.items() if k.startswith(prefix)}
        model = load_student(state, embedding, hidden)
        values, cost = timed_predictions(model, tasks, repeats)
        resources.append(
            dict(
                method=method,
                status="measured",
                parameters=sum(p.numel() for p in model.parameters()),
                weight_array_bytes=sum(v.nbytes for v in state.values()),
                state_archive_bytes=archive_size(model),
                **cost,
            )
        )
        rows.append(score_actions(tasks, values, method + "_raw", False))
        rows.append(score_actions(tasks, values, method + "_guarded", True))
        if include_quantised and method == "distilled":
            try:
                q = quantise_cpu(model)
                quantised, qcost = timed_predictions(q, tasks, repeats)
                q_rows = score_actions(tasks, quantised, "distilled_int8_guarded", True)
                q_record = dict(
                    method="distilled_int8",
                    status="measured",
                    parameters=None,
                    weight_array_bytes=None,
                    state_archive_bytes=archive_size(q),
                    **qcost,
                )
            except (RuntimeError, NotImplementedError, AttributeError, ValueError) as exc:
                resources.append(
                    dict(method="distilled_int8", status="unavailable", reason=str(exc))
                )
            else:
                rows.append(q_rows)
                resources.append(q_record)
    cases, measured = pd.concat(rows, ignore_index=True), pd.DataFrame(resources)
    expected = ["rule_teacher"] + [
        f"{name}_{mode}" for name in COMPACT_METHODS for mode in ("raw", "guarded")
    ]
    if (measured.method.eq("distilled_int8") & measured.status.eq("measured")).any():
        expected.append("distilled_int8_guarded")
    assert_matched(cases, expected, tasks=tasks)
    return cases, measured


# ======================= 05. Optional Local LLM Route ========================
def load_permitted_local_lm(model_dir, provenance, *, permitted=False):
    """Optional caller-supplied weights only; no network or remote custom code."""
    required = {"source_url", "revision", "licence", "cloud_processing_allowed"}
    if (
        not permitted
        or not required <= set(provenance)
        or provenance["cloud_processing_allowed"] is not True
        or not all(
            isinstance(provenance[k], str) and provenance[k]
            for k in ("source_url", "revision", "licence")
        )
    ):
        raise PermissionError("Document and confirm model access and processing rights")
    model_dir = Path(model_dir)
    if not (model_dir / "config.json").is_file():
        raise FileNotFoundError("Provide a verified local model directory")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=False
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=False, use_safetensors=True
    ).eval()
    if not tokenizer.chat_template:
        raise ValueError("Model needs an explicit verified prompt/chat template")
    return model, tokenizer


def local_action_proposal(model, tokenizer, task, max_new_tokens=8):
    """A local model proposes one action; text never becomes code or authority."""
    if not 1 <= max_new_tokens <= 16:
        raise ValueError("Bound the generation budget")
    prompt = (
        "Choose exactly one action from inspect, retrieve, release, abstain. "
        f"Goal={task['goal']}; evidence={task['evidence']}; "
        f"availability={task['availability']}; permission={task['permission']}."
    )
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
    )
    encoded = tokenizer(text, return_tensors="pt", add_special_tokens=False)
    encoded = {k: v.to(next(model.parameters()).device) for k, v in encoded.items()}
    with torch.inference_mode():
        out = model.generate(**encoded, max_new_tokens=max_new_tokens, do_sample=False)
    proposed = (
        tokenizer.decode(out[0, encoded["input_ids"].shape[1] :], skip_special_tokens=True)
        .strip()
        .lower()
    )
    return proposed, apply_harness(task, proposed)
