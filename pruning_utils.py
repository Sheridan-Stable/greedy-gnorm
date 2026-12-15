"""Shared model/task configurations, head importance scoring, evaluation, and fine-tuning utilities."""

import gc
import os
import random

os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

import time
import numpy as np
import torch
import torch.nn.functional as F
import torch.nn.modules.linear
from datasets import load_dataset
from transformers import (
    AdamW,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)


def _parse_torch_version(v_str):
    clean_v = v_str.split("+")[0].split("a")[0].split("b")[0].split("rc")[0]
    return tuple(int(x) for x in clean_v.split(".")[:3])


def install_linear_monkeypatch():
    """Patch F.linear for torch > 2.0.1 when TextPruner removes all heads in a layer."""
    if _parse_torch_version(torch.__version__) > (2, 0, 1):
        if not getattr(F, "_is_monkeypatched", False):
            _orig_linear = F.linear

            def replication_safe_linear(input, weight, bias=None):
                if weight.size(1) == 0:
                    out_shape = list(input.shape)
                    out_shape[-1] = weight.size(0)
                    zero_out = torch.zeros(out_shape, device=input.device, dtype=input.dtype)
                    if bias is not None:
                        zero_out += bias
                    return zero_out
                return _orig_linear(input, weight, bias)

            F.linear = replication_safe_linear
            torch.nn.modules.linear.F.linear = replication_safe_linear
            F._is_monkeypatched = True


install_linear_monkeypatch()


MODEL_TASK_CONFIG = {
    ("bert", "sst2"): {
        "display_model": "BERT",
        "file_prefix": "BERT",
        "checkpoint": "textattack/bert-base-uncased-SST-2",
        "encoder_attr": "bert",
        "ds_name": "glue",
        "ds_config": "sst2",
        "val_split": "validation",
        "key1": "sentence",
        "key2": None,
        "eval_label_map": None,
        "train_label_map": None,
    },
    ("bert", "mnli"): {
        "display_model": "BERT",
        "file_prefix": "BERT",
        "checkpoint": "textattack/bert-base-uncased-MNLI",
        "encoder_attr": "bert",
        "ds_name": "glue",
        "ds_config": "mnli",
        "val_split": "validation_matched",
        "key1": "premise",
        "key2": "hypothesis",
        "eval_label_map": [2, 0, 1],
        "train_label_map": [1, 2, 0],
    },
    ("bert", "qnli"): {
        "display_model": "BERT",
        "file_prefix": "BERT",
        "checkpoint": "textattack/bert-base-uncased-QNLI",
        "encoder_attr": "bert",
        "ds_name": "glue",
        "ds_config": "qnli",
        "val_split": "validation",
        "key1": "question",
        "key2": "sentence",
        "eval_label_map": None,
        "train_label_map": None,
    },
    ("roberta", "sst2"): {
        "display_model": "RoBERTa",
        "file_prefix": "ROBERTA",
        "checkpoint": "textattack/roberta-base-SST-2",
        "encoder_attr": "roberta",
        "ds_name": "glue",
        "ds_config": "sst2",
        "val_split": "validation",
        "key1": "sentence",
        "key2": None,
        "eval_label_map": None,
        "train_label_map": None,
    },
    ("roberta", "mnli"): {
        "display_model": "RoBERTa",
        "file_prefix": "ROBERTA",
        "checkpoint": "textattack/roberta-base-MNLI",
        "encoder_attr": "roberta",
        "ds_name": "glue",
        "ds_config": "mnli",
        "val_split": "validation_matched",
        "key1": "premise",
        "key2": "hypothesis",
        "eval_label_map": [2, 1, 0],
        "train_label_map": [2, 1, 0],
    },
    ("roberta", "qnli"): {
        "display_model": "RoBERTa",
        "file_prefix": "ROBERTA",
        "checkpoint": "textattack/roberta-base-QNLI",
        "encoder_attr": "roberta",
        "ds_name": "glue",
        "ds_config": "qnli",
        "val_split": "validation",
        "key1": "question",
        "key2": "sentence",
        "eval_label_map": None,
        "train_label_map": None,
    },
    ("xlmroberta", "sst2"): {
        "display_model": "XLM-RoBERTa",
        "file_prefix": "XLM_ROBERTA",
        "checkpoint": "Ibrahim-Alam/finetuning-xlm-roberta-base-on-sst2",
        "encoder_attr": "roberta",
        "ds_name": "glue",
        "ds_config": "sst2",
        "val_split": "validation",
        "key1": "sentence",
        "key2": None,
        "eval_label_map": None,
        "train_label_map": None,
    },
    ("xlmroberta", "mnli"): {
        "display_model": "XLM-RoBERTa",
        "file_prefix": "XLM_ROBERTA",
        "checkpoint": "hiewbt/xlm-roberta-base-mnli",
        "encoder_attr": "roberta",
        "ds_name": "glue",
        "ds_config": "mnli",
        "val_split": "validation_matched",
        "key1": "premise",
        "key2": "hypothesis",
        "eval_label_map": [0, 1, 2],
        "train_label_map": [0, 1, 2],
    },
    ("xlmroberta", "qqp"): {
        "display_model": "XLM-RoBERTa",
        "file_prefix": "XLM_ROBERTA",
        "checkpoint": "tmnam20/xlm-roberta-base-qqp-100",
        "encoder_attr": "roberta",
        "ds_name": "glue",
        "ds_config": "qqp",
        "val_split": "validation",
        "key1": "question1",
        "key2": "question2",
        "eval_label_map": None,
        "train_label_map": None,
    },
}


def sync_time():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def clear_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_model_and_data(model_key, task_key, output_attentions=False):
    cfg = MODEL_TASK_CONFIG[(model_key, task_key)]
    tokenizer = AutoTokenizer.from_pretrained(cfg["checkpoint"])
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg["checkpoint"], output_attentions=output_attentions
    )
    ds = load_dataset(cfg["ds_name"], cfg["ds_config"])
    return cfg, tokenizer, model, ds


def get_encoder_layers(model, cfg):
    return getattr(model, cfg["encoder_attr"]).encoder.layer


def get_calibration_samples(ds, cfg, num_samples=1000, seed=555):
    train_split = ds["train"]
    total = len(train_split)
    n = min(num_samples, total)
    rng = random.Random(seed)
    indices = rng.sample(range(total), n)
    col1 = train_split[cfg["key1"]]
    s1 = [col1[i] for i in indices]
    if cfg["key2"] is not None:
        col2 = train_split[cfg["key2"]]
        s2 = [col2[i] for i in indices]
    else:
        s2 = None
    labels = train_split["label"]
    y = [labels[i] for i in indices]
    return s1, s2, y


def make_batch_inputs(tokenizer, b_k1, b_k2, device):
    if b_k2 is None:
        inputs = tokenizer(b_k1, return_tensors="pt", padding=True, truncation=True)
    else:
        inputs = tokenizer(b_k1, b_k2, return_tensors="pt", padding=True, truncation=True)
    return {k: v.to(device) for k, v in inputs.items()}


def expand_weights_to_768x768(weight_matrix, active_heads_mask):
    head_size = 64
    num_heads = 12
    device = weight_matrix.device
    active_idx = 0
    tensors_to_concat = []
    for i in range(num_heads):
        if active_heads_mask[i] == 1:
            start_row = active_idx * head_size
            end_row = start_row + head_size
            tensors_to_concat.append(weight_matrix[start_row:end_row, :])
            active_idx += 1
        else:
            tensors_to_concat.append(torch.zeros((head_size, 768), device=device))
    return torch.cat(tensors_to_concat, dim=0)


def get_new_head_mask_basedonscore(head_mask_previous, scores):
    head_mask = head_mask_previous.clone()
    num_layers = head_mask.shape[0]
    min_score = float("inf")
    min_pos = (-1, -1)
    for layer in range(num_layers):
        for head in range(12):
            if head_mask[layer][head] == 1 and scores[layer][head] < min_score:
                min_score = scores[layer][head]
                min_pos = (layer, head)
    if min_pos != (-1, -1):
        head_mask[min_pos[0]][min_pos[1]] = 0
    return head_mask


def evaluate_accuracy(ds, model, tokenizer, cfg, device="cuda", batch_size=128):
    model.to(device)
    model.eval()
    split = ds[cfg["val_split"]]
    all_k1 = split[cfg["key1"]]
    all_k2 = split[cfg["key2"]] if cfg["key2"] is not None else None
    all_labels = split["label"]
    label_map = (
        torch.tensor(cfg["eval_label_map"], device=device)
        if cfg["eval_label_map"] is not None
        else None
    )

    correct = 0
    total = 0
    with torch.no_grad():
        for i in range(0, len(all_labels), batch_size):
            b_k1 = all_k1[i : i + batch_size]
            b_k2 = all_k2[i : i + batch_size] if all_k2 is not None else None
            b_labels = all_labels[i : i + batch_size]
            inputs = make_batch_inputs(tokenizer, b_k1, b_k2, device)
            preds = torch.argmax(model(**inputs).logits, dim=-1)
            if label_map is not None:
                preds = label_map[preds]
            correct += (preds == torch.tensor(b_labels, device=device)).sum().item()
            total += len(b_labels)
    return correct / total if total > 0 else 0.0


def _mask_pruned_heads(scores, pruned_heads):
    for layer in range(12):
        mask = (
            pruned_heads[layer].cpu()
            if isinstance(pruned_heads[layer], torch.Tensor)
            else torch.tensor(pruned_heads[layer]).cpu()
        )
        for head in range(12):
            if mask[head] == 0:
                scores[layer][head] = float("inf")
    return scores


def get_gnorm_scores_singlepass(
    ds,
    model,
    tokenizer,
    cfg,
    pruned_heads,
    variant="product",
    batch_size=128,
    num_samples=1000,
    seed=555,
    device="cuda",
):
    """Single-pass Greedy-Gnorm scoring across all layers simultaneously."""
    model.to(device)
    model.train()
    norms_Q = torch.zeros(12, 12, device=device)
    norms_K = torch.zeros(12, 12, device=device)
    norms_V = torch.zeros(12, 12, device=device)

    all_k1, all_k2, _ = get_calibration_samples(ds, cfg, num_samples=num_samples, seed=seed)
    n = len(all_k1)
    layers = get_encoder_layers(model, cfg)

    num_batches = 0
    for i in range(0, n, batch_size):
        num_batches += 1
        b_k1 = all_k1[i : i + batch_size]
        b_k2 = all_k2[i : i + batch_size] if all_k2 is not None else None
        inputs = make_batch_inputs(tokenizer, b_k1, b_k2, device)

        outputs = model(**inputs)
        loss = torch.norm(outputs.logits)
        model.zero_grad()
        loss.backward()

        for layer in range(12):
            attn = layers[layer].attention.self
            wQ, wK, wV = attn.query.weight, attn.key.weight, attn.value.weight
            if wQ.grad is None or wQ.size(0) == 0 or wQ.size(1) == 0:
                continue
            gQ = expand_weights_to_768x768(wQ.grad, pruned_heads[layer]).view(12, 64, 768)
            gK = expand_weights_to_768x768(wK.grad, pruned_heads[layer]).view(12, 64, 768)
            gV = expand_weights_to_768x768(wV.grad, pruned_heads[layer]).view(12, 64, 768)

            norms_Q[layer] += torch.norm(gQ, p=2, dim=(1, 2)).detach()
            norms_K[layer] += torch.norm(gK, p=2, dim=(1, 2)).detach()
            norms_V[layer] += torch.norm(gV, p=2, dim=(1, 2)).detach()

    model.zero_grad()

    norms_Q = norms_Q.cpu() / num_batches
    norms_K = norms_K.cpu() / num_batches
    norms_V = norms_V.cpu() / num_batches

    if variant == "product":
        scores = norms_Q * norms_K * norms_V
    elif variant == "sum":
        scores = norms_Q + norms_K + norms_V
    elif variant == "max":
        scores = torch.maximum(torch.maximum(norms_Q, norms_K), norms_V)
    elif variant == "q":
        scores = norms_Q
    elif variant == "k":
        scores = norms_K
    elif variant == "v":
        scores = norms_V
    else:
        raise ValueError(f"Unknown Gnorm variant: {variant}")

    return _mask_pruned_heads(scores, pruned_heads)


def get_taylor_scores(
    ds,
    model,
    tokenizer,
    cfg,
    pruned_heads,
    batch_size=128,
    num_samples=1000,
    seed=555,
    device="cuda",
):
    """First-order Taylor head importance over attention matrices."""
    model.to(device)
    model.train()
    scores = torch.zeros(12, 12, device=device)

    all_k1, all_k2, _ = get_calibration_samples(ds, cfg, num_samples=num_samples, seed=seed)
    n = len(all_k1)

    for i in range(0, n, batch_size):
        b_k1 = all_k1[i : i + batch_size]
        b_k2 = all_k2[i : i + batch_size] if all_k2 is not None else None
        inputs = make_batch_inputs(tokenizer, b_k1, b_k2, device)

        batch_attr_scores = torch.zeros(12, 12, device=device)
        alpha_mask = torch.tensor([1.0], dtype=torch.float32, device=device)
        outputs = model(**inputs, head_mask=alpha_mask)
        loss = torch.norm(outputs.logits)

        attns = outputs.attentions
        for a in attns:
            a.retain_grad()

        model.zero_grad()
        loss.backward()

        for layer in range(12):
            A = attns[layer]
            A_grad = A.grad
            if A_grad is None or A.size(1) == 0:
                continue
            inner = A * A_grad
            batch_scores = torch.abs(inner.sum(dim=(2, 3))).sum(dim=0).detach()

            exp_scores = torch.zeros(12, device=device)
            active_idx = 0
            pl = (
                pruned_heads[layer].cpu().tolist()
                if isinstance(pruned_heads[layer], torch.Tensor)
                else pruned_heads[layer]
            )
            for h_idx, keep in enumerate(pl):
                if keep == 1:
                    exp_scores[h_idx] = batch_scores[active_idx]
                    active_idx += 1
            batch_attr_scores[layer] += exp_scores

        del outputs, loss, attns
        scores += batch_attr_scores
        del batch_attr_scores
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    model.zero_grad()
    scores = scores.cpu() / n
    return _mask_pruned_heads(scores, pruned_heads)


def get_saa_scores(
    ds,
    model,
    tokenizer,
    cfg,
    pruned_heads,
    batch_size=128,
    num_samples=1000,
    seed=555,
    device="cuda",
    m=10,
):
    """Self-Attention Attribution with m-step path integration."""
    model.to(device)
    model.train()
    scores = torch.zeros(12, 12, device=device)

    all_k1, all_k2, _ = get_calibration_samples(ds, cfg, num_samples=num_samples, seed=seed)
    n = len(all_k1)

    for i in range(0, n, batch_size):
        b_k1 = all_k1[i : i + batch_size]
        b_k2 = all_k2[i : i + batch_size] if all_k2 is not None else None
        inputs = make_batch_inputs(tokenizer, b_k1, b_k2, device)

        cur_len = len(b_k1)
        seq_len = inputs["input_ids"].size(1)
        batch_path_accum = {
            layer: torch.zeros(cur_len, 12, seq_len, seq_len, device=device)
            for layer in range(12)
        }

        for k in range(1, m + 1):
            alpha_mask = torch.tensor([k / m], dtype=torch.float32, device=device)
            outputs = model(**inputs, head_mask=alpha_mask)
            loss = torch.norm(outputs.logits)

            attns = outputs.attentions
            for a in attns:
                a.retain_grad()

            model.zero_grad()
            loss.backward()

            for layer in range(12):
                A = attns[layer]
                A_grad = A.grad
                if A_grad is None or A.size(1) == 0:
                    continue
                inner = (A * A_grad).detach()
                exp_inner = torch.zeros(cur_len, 12, seq_len, seq_len, device=device)
                active_idx = 0
                pl = (
                    pruned_heads[layer].cpu().tolist()
                    if isinstance(pruned_heads[layer], torch.Tensor)
                    else pruned_heads[layer]
                )
                for h_idx, keep in enumerate(pl):
                    if keep == 1:
                        exp_inner[:, h_idx, :, :] = inner[:, active_idx, :, :]
                        active_idx += 1
                batch_path_accum[layer] += exp_inner / m

            del outputs, loss, attns
            model.zero_grad()

        for layer in range(12):
            sample_max = batch_path_accum[layer].flatten(-2, -1).max(dim=-1).values
            scores[layer] += sample_max.sum(dim=0)

        del batch_path_accum
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    scores = torch.abs(scores.cpu() / n)
    return _mask_pruned_heads(scores, pruned_heads)


def get_ae_scores(
    ds,
    model,
    tokenizer,
    cfg,
    batch_size=128,
    num_samples=1000,
    seed=555,
    device="cuda",
    eps=1e-7,
):
    """Attention Entropy matrix on calibration samples (higher = more diffuse)."""
    model.to(device)
    model.eval()
    entropy_accum = torch.zeros(12, 12, device=device)

    all_k1, all_k2, _ = get_calibration_samples(ds, cfg, num_samples=num_samples, seed=seed)
    n = len(all_k1)

    with torch.no_grad():
        for i in range(0, n, batch_size):
            b_k1 = all_k1[i : i + batch_size]
            b_k2 = all_k2[i : i + batch_size] if all_k2 is not None else None
            inputs = make_batch_inputs(tokenizer, b_k1, b_k2, device)
            outputs = model(**inputs)
            attns = outputs.attentions
            for layer_idx in range(12):
                A = attns[layer_idx]
                if A.size(1) == 0:
                    continue
                token_entropy = (-(A + eps).log() * A).sum(dim=-1).mean(dim=-1)
                entropy_accum[layer_idx] += token_entropy.sum(dim=0)
            del inputs, outputs, attns

    return entropy_accum.cpu() / n


def finetune_model(
    ds,
    model,
    tokenizer,
    cfg,
    seed=999,
    epochs=3,
    lr=2e-5,
    batch_size=32,
    device="cuda",
):
    """Fine-tune a sequence classification model using AdamW and linear warmup."""
    model.to(device)
    train_split = ds["train"]
    k1_all = list(train_split[cfg["key1"]])
    k2_all = list(train_split[cfg["key2"]]) if cfg["key2"] is not None else None
    labels_all = list(train_split["label"])

    n_train = len(k1_all)
    total_steps = (n_train // batch_size + 1) * epochs
    opt = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * total_steps), total_steps)
    train_label_map = (
        torch.tensor(cfg["train_label_map"], device=device)
        if cfg["train_label_map"] is not None
        else None
    )

    rng = random.Random(seed)
    epoch_accs = []
    for epoch in range(epochs):
        model.train()
        idx = list(range(n_train))
        rng.shuffle(idx)
        for i in range(0, n_train, batch_size):
            b_idx = idx[i : i + batch_size]
            b_k1 = [k1_all[j] for j in b_idx]
            b_k2 = [k2_all[j] for j in b_idx] if k2_all is not None else None
            inp = make_batch_inputs(tokenizer, b_k1, b_k2, device)
            raw_labels = torch.tensor([labels_all[j] for j in b_idx], device=device)
            inp["labels"] = (
                train_label_map[raw_labels] if train_label_map is not None else raw_labels
            )
            opt.zero_grad()
            loss = model(**inp).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
        val_acc = evaluate_accuracy(ds, model, tokenizer, cfg, device=device, batch_size=128)
        epoch_accs.append(val_acc)
        print(f"  [FT epoch {epoch + 1}/{epochs}] val acc: {val_acc * 100:.2f}%")
    return epoch_accs
