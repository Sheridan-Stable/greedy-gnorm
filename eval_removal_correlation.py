"""Evaluate rank correlation between head importance scores and leave-one-out removal perturbations."""

import argparse
import glob
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from textpruner import TransformerPruner

try:
    from scipy.stats import kendalltau, spearmanr
except ImportError:
    kendalltau = None
    spearmanr = None

from pruning_utils import (
    clear_memory,
    expand_weights_to_768x768,
    get_calibration_samples,
    get_encoder_layers,
    get_gnorm_scores_singlepass,
    get_new_head_mask_basedonscore,
    get_saa_scores,
    get_taylor_scores,
    load_model_and_data,
    make_batch_inputs,
    set_seed,
    sync_time,
)

SCORE_COLS = [
    "Gnorm_Product",
    "Gnorm_Sum",
    "Gnorm_Max",
    "G_Q",
    "G_K",
    "G_V",
    "Taylor",
    "SAA",
    "Neg_AE",
]

TARGET_COLS = [
    "val_delta_ce_signed",
    "val_delta_ce_abs",
    "val_delta_acc",
    "val_delta_logit_l2",
    "val_delta_phi_abs",
    "cal_delta_ce_signed",
    "cal_delta_ce_abs",
    "cal_delta_logit_l2",
    "cal_delta_phi_abs",
]


def _average_ranks(x):
    """Compute 1-based average ranks matching scipy.stats.rankdata."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    order = np.argsort(x, kind="mergesort")
    sorted_x = x[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def compute_rank_corrs(x, y):
    """Compute Spearman rho and Kendall tau with p-values."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if np.all(x == x[0]) or np.all(y == y[0]):
        return 0.0, 1.0, 0.0, 1.0

    if spearmanr is not None and kendalltau is not None:
        sp = spearmanr(x, y)
        kt = kendalltau(x, y)
        rho = 0.0 if np.isnan(sp.statistic) else float(sp.statistic)
        sp_p = 1.0 if np.isnan(sp.pvalue) else float(sp.pvalue)
        tau = 0.0 if np.isnan(kt.statistic) else float(kt.statistic)
        kt_p = 1.0 if np.isnan(kt.pvalue) else float(kt.pvalue)
        return rho, sp_p, tau, kt_p

    rx = _average_ranks(x)
    ry = _average_ranks(y)
    rx_c = rx - rx.mean()
    ry_c = ry - ry.mean()
    denom = np.sqrt((rx_c ** 2).sum() * (ry_c ** 2).sum())
    rho = float((rx_c * ry_c).sum() / denom) if denom > 0 else 0.0

    n = len(x)
    conc = 0
    disc = 0
    for i in range(n):
        for j in range(i + 1, n):
            prod = (x[i] - x[j]) * (y[i] - y[j])
            if prod > 0:
                conc += 1
            elif prod < 0:
                disc += 1
    tot = n * (n - 1) // 2
    tau = float((conc - disc) / tot) if tot > 0 else 0.0
    return rho, np.nan, tau, np.nan


def set_output_attentions(model, cfg, flag):
    """Toggle output_attentions consistently on top-level and encoder configs."""
    model.config.output_attentions = flag
    enc = getattr(model, cfg["encoder_attr"], None)
    if enc is not None and hasattr(enc, "config"):
        enc.config.output_attentions = flag


def prepare_cached_batches(tokenizer, k1_list, k2_list, raw_labels, train_label_map, batch_size, device):
    """Pre-tokenize batches and cache on device alongside mapped integer labels."""
    batches = []
    n = len(raw_labels)
    tmap = (
        torch.tensor(train_label_map, dtype=torch.long, device=device)
        if train_label_map is not None
        else None
    )
    for i in range(0, n, batch_size):
        b_k1 = k1_list[i : i + batch_size]
        b_k2 = k2_list[i : i + batch_size] if k2_list is not None else None
        enc = make_batch_inputs(tokenizer, b_k1, b_k2, device=device)
        lbl = torch.tensor(raw_labels[i : i + batch_size], dtype=torch.long, device=device)
        if tmap is not None:
            lbl = tmap[lbl]
        batches.append((enc, lbl))
    return batches


def compute_gnorm_family_singlepass(
    ds, model, tokenizer, cfg, head_mask, batch_size, num_samples, seed, device
):
    """Compute G_Q, G_K, G_V in one pass so all Gnorm variants share exact dropout masks."""
    model.to(device)
    model.train()
    set_output_attentions(model, cfg, False)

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
            gQ = expand_weights_to_768x768(wQ.grad, head_mask[layer]).view(12, 64, 768)
            gK = expand_weights_to_768x768(wK.grad, head_mask[layer]).view(12, 64, 768)
            gV = expand_weights_to_768x768(wV.grad, head_mask[layer]).view(12, 64, 768)

            norms_Q[layer] += torch.norm(gQ, p=2, dim=(1, 2)).detach()
            norms_K[layer] += torch.norm(gK, p=2, dim=(1, 2)).detach()
            norms_V[layer] += torch.norm(gV, p=2, dim=(1, 2)).detach()

    model.zero_grad()

    gQ_cpu = norms_Q.cpu() / num_batches
    gK_cpu = norms_K.cpu() / num_batches
    gV_cpu = norms_V.cpu() / num_batches

    return {
        "Gnorm_Product": gQ_cpu * gK_cpu * gV_cpu,
        "Gnorm_Sum": gQ_cpu + gK_cpu + gV_cpu,
        "Gnorm_Max": torch.maximum(torch.maximum(gQ_cpu, gK_cpu), gV_cpu),
        "G_Q": gQ_cpu,
        "G_K": gK_cpu,
        "G_V": gV_cpu,
    }


def compute_neg_ae_scores(
    ds, model, tokenizer, cfg, head_mask, batch_size, num_samples, seed, device, eps=1e-7
):
    """Compute negative Attention Entropy (-AE) mapped onto original 12x12 head positions."""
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
            assert attns is not None, "Expected outputs.attentions with output_attentions=True"
            for layer_idx in range(12):
                A = attns[layer_idx]
                if A.size(1) == 0:
                    continue
                token_entropy = (-(A + eps).log() * A).sum(dim=-1).mean(dim=-1)
                batch_ent_sum = token_entropy.sum(dim=0)
                active_idx = 0
                for head_idx in range(12):
                    if head_mask[layer_idx, head_idx] == 1:
                        entropy_accum[layer_idx, head_idx] += batch_ent_sum[active_idx]
                        active_idx += 1
            del inputs, outputs, attns

    ae = entropy_accum.cpu() / n
    return -ae


def evaluate_split(model, batches, base_logits_list=None):
    """Compute mean cross-entropy, accuracy, mean ||O(B_b)||_F, and optional logit L2 delta."""
    model.eval()
    total_ce = 0.0
    total_correct = 0
    total_samples = 0
    phi_sum = 0.0
    total_logit_l2 = 0.0
    logits_cache = [] if base_logits_list is None else None

    with torch.no_grad():
        for b_idx, (inputs_gpu, lbl_gpu) in enumerate(batches):
            logits_f32 = model(**inputs_gpu).logits.float()

            total_ce += F.cross_entropy(logits_f32, lbl_gpu, reduction="sum").item()
            total_correct += (logits_f32.argmax(dim=-1) == lbl_gpu).sum().item()
            total_samples += lbl_gpu.size(0)
            phi_sum += torch.norm(logits_f32, p="fro").item()

            if base_logits_list is None:
                logits_cache.append(logits_f32)
            else:
                diff_l2 = torch.norm(logits_f32 - base_logits_list[b_idx], p=2, dim=-1).sum().item()
                total_logit_l2 += diff_l2

    mean_ce = total_ce / total_samples
    acc = total_correct / total_samples
    mean_phi = phi_sum / len(batches)
    mean_logit_l2 = (total_logit_l2 / total_samples) if base_logits_list is not None else 0.0
    return mean_ce, acc, mean_phi, mean_logit_l2, logits_cache


def summarize_dataframe(df):
    """Compute Spearman rho, Kendall tau, and quartile averages for one per-head DataFrame."""
    summary_rows = []
    q_count = max(1, len(df) // 4)
    model_name = str(df["model"].iloc[0])
    task_name = str(df["task"].iloc[0])
    step_val = int(df["step"].iloc[0])
    seed_val = int(df["seed"].iloc[0]) if "seed" in df.columns else -1

    for sc in SCORE_COLS:
        order = np.argsort(df[sc].to_numpy(dtype=np.float64), kind="mergesort")
        bot_idx = order[:q_count]
        top_idx = order[-q_count:]

        bot25_ce_abs = float(df.iloc[bot_idx]["val_delta_ce_abs"].mean())
        top25_ce_abs = float(df.iloc[top_idx]["val_delta_ce_abs"].mean())
        top_bot_ratio = float(top25_ce_abs / bot25_ce_abs) if bot25_ce_abs > 0 else np.nan

        s_entry = {
            "model": model_name,
            "task": task_name,
            "step": step_val,
            "seed": seed_val,
            "n_heads": len(df),
            "method": sc,
            "bot25_val_delta_ce_signed": float(df.iloc[bot_idx]["val_delta_ce_signed"].mean()),
            "top25_val_delta_ce_signed": float(df.iloc[top_idx]["val_delta_ce_signed"].mean()),
            "bot25_val_delta_ce_abs": bot25_ce_abs,
            "top25_val_delta_ce_abs": top25_ce_abs,
            "top_bot_val_delta_ce_abs_ratio": top_bot_ratio,
            "bot25_val_delta_logit_l2": float(df.iloc[bot_idx]["val_delta_logit_l2"].mean()),
            "top25_val_delta_logit_l2": float(df.iloc[top_idx]["val_delta_logit_l2"].mean()),
        }
        for tgt in TARGET_COLS:
            rho, sp_p, tau, kt_p = compute_rank_corrs(df[sc].to_numpy(), df[tgt].to_numpy())
            s_entry[f"rho_{tgt}"] = rho
            s_entry[f"p_rho_{tgt}"] = sp_p
            s_entry[f"tau_{tgt}"] = tau
            s_entry[f"p_tau_{tgt}"] = kt_p
        summary_rows.append(s_entry)
    return summary_rows


def _safe_mean_std(vals):
    arr = np.asarray(vals, dtype=np.float64)
    mean_v = float(np.nanmean(arr))
    std_v = float(np.nanstd(arr, ddof=1)) if len(arr) > 1 else 0.0
    return mean_v, std_v


def aggregate_all_per_head(output_dir):
    """Aggregate *_seed*_per_head.csv files into per-seed and 4-seed summary CSVs."""
    paths = sorted(glob.glob(os.path.join(output_dir, "*_seed*_per_head.csv")))
    if not paths:
        paths = sorted(glob.glob(os.path.join(output_dir, "*_per_head.csv")))
    if not paths:
        raise FileNotFoundError(f"No *_per_head.csv files found in {output_dir}")

    dfs = [pd.read_csv(p) for p in paths]
    dfs.sort(
        key=lambda d: (
            str(d["model"].iloc[0]),
            str(d["task"].iloc[0]),
            int(d["step"].iloc[0]),
            int(d["seed"].iloc[0]) if "seed" in d.columns else -1,
        )
    )

    per_seed_rows = []
    for df in dfs:
        per_seed_rows.extend(summarize_dataframe(df))

    per_seed_df = pd.DataFrame(per_seed_rows)
    per_seed_path = os.path.join(output_dir, "removal_correlation_per_seed.csv")
    per_seed_df.to_csv(per_seed_path, index=False)

    method_rank = {m: idx for idx, m in enumerate(SCORE_COLS)}
    grouped = {}
    for r in per_seed_rows:
        key = (r["model"], r["task"], r["step"], r["method"])
        grouped.setdefault(key, []).append(r)

    summary_rows = []
    for key in sorted(
        grouped.keys(),
        key=lambda k: (k[0], k[1], k[2], method_rank.get(k[3], 999)),
    ):
        rows_g = grouped[key]
        model_name, task_name, step_val, method_name = key
        m_bot_ce, _ = _safe_mean_std([x["bot25_val_delta_ce_abs"] for x in rows_g])
        m_top_ce, _ = _safe_mean_std([x["top25_val_delta_ce_abs"] for x in rows_g])
        m_ratio, s_ratio = _safe_mean_std([x["top_bot_val_delta_ce_abs_ratio"] for x in rows_g])
        m_bot_l2, _ = _safe_mean_std([x["bot25_val_delta_logit_l2"] for x in rows_g])
        m_top_l2, _ = _safe_mean_std([x["top25_val_delta_logit_l2"] for x in rows_g])

        agg = {
            "model": model_name,
            "task": task_name,
            "step": step_val,
            "n_heads": int(rows_g[0]["n_heads"]),
            "n_seeds": len(rows_g),
            "method": method_name,
            "mean_bot25_val_delta_ce_abs": m_bot_ce,
            "mean_top25_val_delta_ce_abs": m_top_ce,
            "mean_top_bot_val_delta_ce_abs_ratio": m_ratio,
            "std_top_bot_val_delta_ce_abs_ratio": s_ratio,
            "mean_bot25_val_delta_logit_l2": m_bot_l2,
            "mean_top25_val_delta_logit_l2": m_top_l2,
        }
        for tgt in TARGET_COLS:
            rhos = [x[f"rho_{tgt}"] for x in rows_g]
            ps = [x[f"p_rho_{tgt}"] for x in rows_g]
            taus = [x[f"tau_{tgt}"] for x in rows_g]
            m_rho, s_rho = _safe_mean_std(rhos)
            m_tau, s_tau = _safe_mean_std(taus)
            agg[f"mean_rho_{tgt}"] = m_rho
            agg[f"std_rho_{tgt}"] = s_rho
            agg[f"n_sig_p05_{tgt}"] = int(sum(1 for p in ps if np.isfinite(p) and p <= 0.05))
            agg[f"max_p_rho_{tgt}"] = float(np.nanmax(ps))
            agg[f"mean_tau_{tgt}"] = m_tau
            agg[f"std_tau_{tgt}"] = s_tau
        summary_rows.append(agg)

    summary_df = pd.DataFrame(summary_rows)
    summary_path = os.path.join(output_dir, "removal_correlation_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    print(
        f"Saved per-seed ({len(per_seed_df)} rows) to {per_seed_path} and "
        f"aggregated summary ({len(summary_df)} rows across {len(dfs)} checkpoints) to {summary_path}"
    )
    return summary_df


def run_checkpoint(
    model, head_mask, cfg, ds, tokenizer, val_batches, cal_batches, task_key, step, seed, batch_size, num_samples, output_dir, device
):
    """Score all active heads and measure leave-one-out removal perturbations for one checkpoint."""
    t_start = sync_time()
    model.to(device)
    print(f"\n=== Evaluating {cfg['display_model']} {task_key.upper()} | Step {step} ({int(head_mask.sum().item())} active heads) ===")

    set_output_attentions(model, cfg, False)
    base_val_ce, base_val_acc, base_val_phi, _, base_val_logits = evaluate_split(model, val_batches)
    base_cal_ce, _, base_cal_phi, _, base_cal_logits = evaluate_split(model, cal_batches)
    print(
        f"  Base val_acc={base_val_acc:.4f}, val_ce={base_val_ce:.4f}, val_phi={base_val_phi:.4f} | "
        f"cal_ce={base_cal_ce:.4f}, cal_phi={base_cal_phi:.4f}"
    )

    set_seed(seed)
    score_dict = compute_gnorm_family_singlepass(
        ds, model, tokenizer, cfg, head_mask, batch_size, num_samples, seed, device
    )

    set_output_attentions(model, cfg, True)
    score_dict["Taylor"] = get_taylor_scores(
        ds, model, tokenizer, cfg, head_mask,
        batch_size=batch_size, num_samples=num_samples, seed=seed, device=device,
    )
    score_dict["SAA"] = get_saa_scores(
        ds, model, tokenizer, cfg, head_mask,
        batch_size=batch_size, num_samples=num_samples, seed=seed, device=device, m=10,
    )
    score_dict["Neg_AE"] = compute_neg_ae_scores(
        ds, model, tokenizer, cfg, head_mask,
        batch_size=batch_size, num_samples=num_samples, seed=seed, device=device,
    )
    set_output_attentions(model, cfg, False)
    clear_memory()
    print(f"  Scoring finished in {sync_time() - t_start:.1f}s")

    t_loo = sync_time()
    layers = get_encoder_layers(model, cfg)
    rows = []
    for layer in range(12):
        out_dense = layers[layer].attention.output.dense
        active_idx = 0
        for head in range(12):
            if head_mask[layer, head] != 1:
                continue
            c0 = active_idx * 64
            c1 = (active_idx + 1) * 64
            with torch.no_grad():
                saved = out_dense.weight[:, c0:c1].detach().clone()
                out_dense.weight[:, c0:c1].zero_()

            val_ce, val_acc, val_phi, val_l2, _ = evaluate_split(
                model, val_batches, base_logits_list=base_val_logits
            )
            cal_ce, _, cal_phi, cal_l2, _ = evaluate_split(
                model, cal_batches, base_logits_list=base_cal_logits
            )

            with torch.no_grad():
                out_dense.weight[:, c0:c1].copy_(saved)

            row = {
                "model": cfg["display_model"],
                "task": task_key.upper(),
                "step": step,
                "seed": int(seed),
                "layer": layer,
                "head": head,
            }
            for sc in SCORE_COLS:
                val = float(score_dict[sc][layer, head].item())
                assert np.isfinite(val), f"Non-finite score {sc} at L{layer}H{head}"
                row[sc] = val

            row["val_delta_ce_signed"] = val_ce - base_val_ce
            row["val_delta_ce_abs"] = abs(val_ce - base_val_ce)
            row["val_delta_acc"] = base_val_acc - val_acc
            row["val_delta_logit_l2"] = val_l2
            row["val_delta_phi_abs"] = abs(val_phi - base_val_phi)
            row["cal_delta_ce_signed"] = cal_ce - base_cal_ce
            row["cal_delta_ce_abs"] = abs(cal_ce - base_cal_ce)
            row["cal_delta_logit_l2"] = cal_l2
            row["cal_delta_phi_abs"] = abs(cal_phi - base_cal_phi)
            rows.append(row)
            active_idx += 1

    print(f"  Leave-one-out sweep ({len(rows)} heads) finished in {sync_time() - t_loo:.1f}s")
    del base_val_logits, base_cal_logits
    clear_memory()

    df = pd.DataFrame(rows)
    per_head_path = os.path.join(
        output_dir, f"{cfg['file_prefix']}_{task_key}_step{step}_seed{seed}_per_head.csv"
    )
    df.to_csv(per_head_path, index=False)

    summary_rows = summarize_dataframe(df)
    print(f"\n--- Summary: {cfg['display_model']} {task_key.upper()} Step {step} (n={len(df)}) ---")
    hdr = f"{'Method':14s} | {'rho(dCE)':>8s} {'rho(|dCE|)':>10s} {'rho(dL2)':>9s} {'rho(calCE)':>10s} | {'Bot25 dCE':>9s} {'Top25 dCE':>9s} | {'Bot25 L2':>8s} {'Top25 L2':>8s}"
    print(hdr)
    print("-" * len(hdr))
    for r in summary_rows:
        print(
            f"{r['method']:14s} | "
            f"{r['rho_val_delta_ce_signed']:8.4f} "
            f"{r['rho_val_delta_ce_abs']:10.4f} "
            f"{r['rho_val_delta_logit_l2']:9.4f} "
            f"{r['rho_cal_delta_ce_signed']:10.4f} | "
            f"{r['bot25_val_delta_ce_signed']:9.5f} "
            f"{r['top25_val_delta_ce_signed']:9.5f} | "
            f"{r['bot25_val_delta_logit_l2']:8.4f} "
            f"{r['top25_val_delta_logit_l2']:8.4f}"
        )


def parse_configs(config_str):
    """Parse 'model:task:step1,step2;...' specification into structured tuples."""
    parsed = []
    for entry in config_str.split(";"):
        entry = entry.strip()
        if not entry:
            continue
        model_key, task_key, steps_str = entry.split(":")
        steps = sorted({int(s.strip()) for s in steps_str.split(",") if s.strip()})
        parsed.append((model_key.strip(), task_key.strip(), steps))
    return parsed


def main():
    parser = argparse.ArgumentParser(
        description="Leave-one-out head removal correlation evaluation across importance criteria"
    )
    parser.add_argument(
        "--configs",
        type=str,
        default="bert:sst2:0,72;bert:mnli:0,72;bert:qnli:0,72;roberta:sst2:0,72;roberta:mnli:0,72;roberta:qnli:0,72;xlmroberta:sst2:0,72;xlmroberta:mnli:0,72;xlmroberta:qqp:0,72",
        help="Semicolon-separated model:task:step1,step2 targets",
    )
    parser.add_argument("--seed", type=int, default=555)
    parser.add_argument("--num_samples", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument(
        "--output_dir",
        type=str,
        default="experiments_results/ablation/removal_correlation",
    )
    parser.add_argument("--aggregate_only", action="store_true")
    parser.add_argument("--skip_aggregate", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    if args.aggregate_only:
        aggregate_all_per_head(args.output_dir)
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    configs = parse_configs(args.configs)

    for model_key, task_key, target_steps in configs:
        set_seed(args.seed)
        cfg, tokenizer, model, ds = load_model_and_data(
            model_key, task_key, output_attentions=False
        )
        model.to(device)

        val_split = ds[cfg["val_split"]]
        val_batches = prepare_cached_batches(
            tokenizer,
            list(val_split[cfg["key1"]]),
            list(val_split[cfg["key2"]]) if cfg["key2"] is not None else None,
            list(val_split["label"]),
            cfg["train_label_map"],
            args.batch_size,
            device,
        )

        cal_k1, cal_k2, cal_lbl = get_calibration_samples(
            ds, cfg, num_samples=args.num_samples, seed=args.seed
        )
        cal_batches = prepare_cached_batches(
            tokenizer,
            cal_k1,
            cal_k2,
            cal_lbl,
            cfg["train_label_map"],
            args.batch_size,
            device,
        )

        head_mask = torch.ones(12, 12)
        if 0 in target_steps:
            run_checkpoint(
                model, head_mask, cfg, ds, tokenizer, val_batches, cal_batches,
                task_key, 0, args.seed, args.batch_size, args.num_samples, args.output_dir, device,
            )

        max_step = max(target_steps)
        if max_step > 0:
            t_prune = sync_time()
            print(f"\nPruning {cfg['display_model']} {task_key.upper()} to step {max_step} via single-pass Greedy-Gnorm Product...")
            for step in range(1, max_step + 1):
                scores = get_gnorm_scores_singlepass(
                    ds, model, tokenizer, cfg, head_mask,
                    variant="product", batch_size=args.batch_size,
                    num_samples=args.num_samples, seed=args.seed, device=device,
                )
                head_mask = get_new_head_mask_basedonscore(head_mask, scores)
                TransformerPruner(model).prune(head_mask=head_mask, save_model=False)
                if step in target_steps:
                    print(f"  Reached step {step} in {sync_time() - t_prune:.1f}s")
                    run_checkpoint(
                        model, head_mask, cfg, ds, tokenizer, val_batches, cal_batches,
                        task_key, step, args.seed, args.batch_size, args.num_samples, args.output_dir, device,
                    )

        del model, ds, tokenizer, val_batches, cal_batches
        clear_memory()

    if not args.skip_aggregate:
        aggregate_all_per_head(args.output_dir)


if __name__ == "__main__":
    main()
