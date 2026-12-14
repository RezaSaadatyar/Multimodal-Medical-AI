# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Transparent LoRA arithmetic and actual PEFT / bitsandbytes integration."""
from __future__ import annotations

import gc
import math
import tempfile
from pathlib import Path

import torch
from torch import nn

from medical_lm import load_decoder, input_device, predict_qa, verify_tokenizer_config
from instruction_data import collate, batch_loss, restore_records, train_model


# =========================== 01. Low-rank Update =============================
class LoRALinear(nn.Module):
    def __init__(self, base, rank=4, alpha=8.):
        super().__init__()
        if rank < 1 or rank > min(base.in_features, base.out_features):
            raise ValueError("Invalid rank.")
        self.base = base.requires_grad_(False)
        self.rank = rank
        self.scale = alpha/rank
        self.A = nn.Parameter(base.weight.new_empty(rank,base.in_features))
        self.B = nn.Parameter(base.weight.new_zeros(base.out_features,rank))
        nn.init.kaiming_uniform_(self.A,a=math.sqrt(5))

    def forward(self,x):
        return self.base(x) + self.scale*(x@self.A.T)@self.B.T

    def merged_weight(self):
        return self.base.weight + self.scale*(self.B@self.A)


# ============================ 02. Real Adaptation ============================
def quantised_base(config, cache, device, compute_dtype):
    if device.type != "cuda":
        raise RuntimeError("This QLoRA route requires a supported NVIDIA GPU.")
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    quant = BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=compute_dtype)
    model = AutoModelForCausalLM.from_pretrained(
        config["model_id"],revision=config["model_revision"],
        cache_dir=str(cache),trust_remote_code=False,use_safetensors=True,
        quantization_config=quant,device_map={"": device.index or 0},
        torch_dtype=compute_dtype)
    check_quantised(model)
    return model


def check_quantised(model):
    import bitsandbytes as bnb
    layers=[x for x in model.modules() if isinstance(x,bnb.nn.Linear4bit)]
    if not getattr(model,"is_loaded_in_4bit",False) or not layers:
        raise RuntimeError("No actual bitsandbytes 4-bit base found.")
    if not all(isinstance(x.weight,bnb.nn.Params4bit) and
               x.weight.quant_state is not None for x in layers):
        raise RuntimeError("4-bit parameter state is not initialised.")
    for layer in layers:
        state = layer.weight.quant_state
        if getattr(state, "quant_type", None) != "nf4":
            raise RuntimeError("A loaded four-bit layer is not NF4.")
        if not getattr(state, "nested", False) or getattr(state, "state2", None) is None:
            raise RuntimeError("Expected double-quantised scale metadata.")
        if layer.weight.requires_grad:
            raise RuntimeError("Quantised base weight must remain frozen.")
    return len(layers)


def adapter_model(config, cache, device, quantised=False, rank=8, alpha=16):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    compute_dtype = torch.bfloat16 if (
        device.type=="cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    if quantised:
        base=quantised_base(config,cache,device,compute_dtype)
        base=prepare_model_for_kbit_training(base,use_gradient_checkpointing=True)
    else:
        base=load_decoder(config["model_id"],config["model_revision"],
                          cache,device,compute_dtype)
        base.gradient_checkpointing_enable()
        base.enable_input_require_grads()
    base.config.use_cache=False
    candidates={"q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"}
    targets=sorted({name.rsplit(".",1)[-1] for name,module in base.named_modules()
                    if name.rsplit(".",1)[-1] in candidates and
                    isinstance(module,nn.Linear)})
    if not {"q_proj","v_proj"}.issubset(targets):
        raise RuntimeError("Inspect architecture-specific target modules.")
    cfg=LoraConfig(r=rank,lora_alpha=alpha,lora_dropout=0.05,
                   target_modules=targets,bias="none",task_type="CAUSAL_LM",
                   revision=config["model_revision"])
    base_footprint=int(base.get_memory_footprint())
    model=get_peft_model(base,cfg)
    if any(p.requires_grad and "lora_" not in name
           for name,p in model.named_parameters()):
        raise RuntimeError("Non-adapter parameter is trainable.")
    meta=dict(method="qlora_nf4" if quantised else "lora",
              quantised=quantised,rank=rank,alpha=alpha,dropout=.05,
              quant_type="nf4" if quantised else None,
              double_quantisation=bool(quantised),
              base_revision=config["model_revision"],
              tokenizer_revision=config["tokenizer_revision"],
              target_modules=targets,compute_dtype=str(compute_dtype),
              base_memory_footprint_bytes=base_footprint,
              four_bit_layers=check_quantised(model) if quantised else 0,
              trainable_parameters=sum(p.numel() for p in model.parameters()
                                       if p.requires_grad),
              logical_base_parameters=config["total_parameters"])
    return model,meta


def verify_gradients(model, tok, example):
    """One isolated forward/backward; no optimiser update."""
    model.train()
    model.zero_grad(set_to_none=True)
    batch={k:v.to(input_device(model)) for k,v in
           collate([example],tok.pad_token_id).items()}
    loss,count=batch_loss(model,batch)
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite adapter loss.")
    loss.backward()
    trainable=[p for p in model.parameters() if p.requires_grad]
    gradients=[p.grad for p in trainable if p.grad is not None]
    if any(p.grad is not None for p in model.parameters() if not p.requires_grad):
        raise RuntimeError("Frozen parameter received a gradient.")
    if not gradients or not all(torch.isfinite(g).all() for g in gradients):
        raise FloatingPointError("Missing or non-finite adapter gradients.")
    if not any(torch.count_nonzero(g).item() for g in gradients):
        raise RuntimeError("All adapter gradients are zero.")
    model.zero_grad(set_to_none=True)
    return {"valid_target_tokens":count,"adapter_gradient_check":True}


def reload_adapter(config, cache, device, checkpoint, meta):
    from peft import PeftConfig, PeftModel
    from transformers import AutoTokenizer
    saved=PeftConfig.from_pretrained(checkpoint)
    if saved.base_model_name_or_path != config["model_id"]:
        raise ValueError("Adapter base identifier differs from the study.")
    if set(saved.target_modules)!=set(meta["target_modules"]):
        raise ValueError("Adapter target modules differ.")
    if (saved.r != meta["rank"] or saved.lora_alpha != meta["alpha"]
            or not math.isclose(saved.lora_dropout, meta["dropout"])
            or saved.bias != "none" or saved.task_type != "CAUSAL_LM"):
        raise ValueError("Adapter architecture or task configuration differs.")
    if (saved.revision != config["model_revision"]
            or meta["base_revision"] != config["model_revision"]
            or meta["tokenizer_revision"] != config["tokenizer_revision"]):
        raise ValueError("Adapter base or tokenizer revision differs.")
    if meta["quantised"] and (meta["quant_type"] != "nf4"
                             or not meta["double_quantisation"]):
        raise ValueError("Expected the recorded NF4 double-quantised base.")
    dtype=getattr(torch,meta["compute_dtype"].split(".")[-1])
    base=(quantised_base(config,cache,device,dtype) if meta["quantised"]
          else load_decoder(config["model_id"],config["model_revision"],cache,device,dtype))
    model=PeftModel.from_pretrained(base,checkpoint,is_trainable=False)
    if meta["quantised"]:
        check_quantised(model)
    tok=AutoTokenizer.from_pretrained(checkpoint,trust_remote_code=False)
    return model.eval(),tok


# =================== 03. One Adapter Fit and Verified Reload ===================
def fit_adapter(config, tok, records, table, root, cache, device, *,
                quantised, rank, alpha, epochs, learning_rate, accumulation):
    """Train one route and score the saved Validation-selected adapter."""
    torch.manual_seed(config["seed"])
    model, meta = adapter_model(config, cache, device, quantised, rank, alpha)
    meta.update(verify_gradients(model, tok, records["train"][0]))
    method = meta["method"]
    checkpoint_parent = cache / f"05_{method}"
    checkpoint_parent.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(tempfile.mkdtemp(prefix="run-", dir=checkpoint_parent))
    history, resource = train_model(
        model, tok, records, checkpoint, epochs=epochs, lr=learning_rate,
        accumulation=accumulation, seed=config["seed"])
    del model
    gc.collect()
    torch.cuda.empty_cache()

    model, reloaded_tok = reload_adapter(config, cache, device, checkpoint, meta)
    verify_tokenizer_config(reloaded_tok, config)
    restore_records(table, reloaded_tok, config["max_length"])
    predictions = predict_qa(model, reloaded_tok, table, config, method)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    resource.update(meta)
    artefact = dict(meta, checkpoint=str(checkpoint.relative_to(root)),
                    base_model=config["model_id"], base_revision=config["model_revision"],
                    tokenizer_revision=config["tokenizer_revision"],
                    format="PEFT safetensors and tokenizer directory")
    return predictions, history, resource, artefact
