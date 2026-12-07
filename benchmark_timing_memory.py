"""Benchmark single-pass Greedy-Gnorm wall-clock timing, accuracy, and peak GPU memory (VRAM) on XLM-RoBERTa MNLI."""

import argparse
import os

import pandas as pd
import torch
from textpruner import TransformerPruner

from pruning_utils import (
    clear_memory,
    evaluate_accuracy,
    get_gnorm_scores_singlepass,
    get_new_head_mask_basedonscore,
    get_saa_scores,
    get_taylor_scores,
    load_model_and_data,
    set_seed,
    sync_time,
)


def benchmark_step0_memory_and_speed(cfg, tokenizer, ds, seed, batch_size, num_samples, device):
    """Measure Step-0 scoring time and peak GPU VRAM for Gnorm, Taylor, and SAA."""
    records = []
    head_mask = torch.ones(12, 12)
    specs = [
        ("Greedy-Gnorm (Single-Pass)", False, "gnorm"),
        ("Taylor Importance (Dynamic)", True, "taylor"),
        ("Self-Attention Attribution (Dynamic, m=10)", True, "saa"),
    ]
    for label, out_attn, kind in specs:
        clear_memory()
        _, _, model, _ = load_model_and_data("xlmroberta", "mnli", output_attentions=out_attn)
        model.to(device)
        base_mem_mb = (
            torch.cuda.memory_allocated(device) / (1024 ** 2)
            if torch.cuda.is_available()
            else 0.0
        )
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)

        t0 = sync_time()
        if kind == "gnorm":
            _ = get_gnorm_scores_singlepass(
                ds,
                model,
                tokenizer,
                cfg,
                head_mask,
                variant="product",
                batch_size=batch_size,
                num_samples=num_samples,
                seed=seed,
                device=device,
            )
        elif kind == "taylor":
            _ = get_taylor_scores(
                ds,
                model,
                tokenizer,
                cfg,
                head_mask,
                batch_size=batch_size,
                num_samples=num_samples,
                seed=seed,
                device=device,
            )
        else:
            _ = get_saa_scores(
                ds,
                model,
                tokenizer,
                cfg,
                head_mask,
                batch_size=batch_size,
                num_samples=num_samples,
                seed=seed,
                device=device,
                m=10,
            )
        dt = sync_time() - t0
        peak_mem_mb = (
            torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            if torch.cuda.is_available()
            else 0.0
        )
        records.append(
            {
                "Method": label,
                "output_attentions": out_attn,
                "Step0_Score_Time_sec": dt,
                "Base_Model_VRAM_MB": base_mem_mb,
                "Peak_VRAM_MB": peak_mem_mb,
                "Delta_Activation_VRAM_MB": peak_mem_mb - base_mem_mb,
            }
        )
        print(
            f"[VRAM Step 0] {label}: time={dt:.2f}s | peak={peak_mem_mb:.1f} MB "
            f"(base={base_mem_mb:.1f} MB, delta={peak_mem_mb - base_mem_mb:.1f} MB)"
        )
        del model
        clear_memory()
    return pd.DataFrame(records)


def run_full_singlepass_timing(cfg, tokenizer, model, ds, seed, batch_size, num_samples, device):
    """Run all 144 single-pass Greedy-Gnorm pruning steps with detailed timing breakdown."""
    head_mask = torch.ones(12, 12)
    initial_acc = evaluate_accuracy(ds, model, tokenizer, cfg, device=device, batch_size=batch_size)
    accs = [initial_acc]
    step_rows = []
    print(f"[Single-Pass Gnorm] pruned heads: 0 acc: {initial_acc:.4f}")

    total_start = sync_time()
    for step in range(1, 145):
        step_start = sync_time()

        t_s0 = sync_time()
        scores = get_gnorm_scores_singlepass(
            ds,
            model,
            tokenizer,
            cfg,
            head_mask,
            variant="product",
            batch_size=batch_size,
            num_samples=num_samples,
            seed=seed,
            device=device,
        )
        score_sec = sync_time() - t_s0

        t_p0 = sync_time()
        head_mask = get_new_head_mask_basedonscore(head_mask, scores)
        pruner = TransformerPruner(model)
        pruner.prune(head_mask=head_mask, save_model=False)
        prune_sec = sync_time() - t_p0

        t_e0 = sync_time()
        acc = evaluate_accuracy(ds, model, tokenizer, cfg, device=device, batch_size=batch_size)
        eval_sec = sync_time() - t_e0

        step_sec = sync_time() - step_start
        accs.append(acc)
        step_rows.append(
            {
                "Step": step,
                "Heads Pruned": step,
                "Time_Gnorm_sec": step_sec,
                "Score_Time_sec": score_sec,
                "Prune_Time_sec": prune_sec,
                "Eval_Time_sec": eval_sec,
                "Accuracy_Gnorm_SinglePass": acc,
            }
        )
        print(
            f"[Single-Pass Gnorm] step {step:3d}/144 | acc: {acc:.4f} | "
            f"total: {step_sec:.2f}s (score={score_sec:.2f}s, eval={eval_sec:.2f}s)"
        )

    total_sec = sync_time() - total_start
    print(f"[Single-Pass Gnorm] Total 144-step time: {total_sec:.2f}s ({total_sec / 60:.2f} min)")
    return accs, step_rows, total_sec


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark single-pass Greedy-Gnorm timing, accuracy, and step-0 peak GPU memory"
    )
    parser.add_argument("--seed", type=int, default=555)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_samples", type=int, default=1000)
    parser.add_argument("--output_dir", type=str, default="experiments_results/timing")
    parser.add_argument("--skip_vram", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    cfg, tokenizer, model, ds = load_model_and_data(
        "xlmroberta", "mnli", output_attentions=False
    )

    accs, step_rows, total_sec = run_full_singlepass_timing(
        cfg, tokenizer, model, ds, args.seed, args.batch_size, args.num_samples, device
    )

    df_acc = pd.DataFrame(
        {"Heads Pruned": list(range(145)), "Accuracy_Gnorm_SinglePass": accs}
    )
    acc_path = os.path.join(
        args.output_dir, f"XLM_ROBERTA_mnli_singlepass_benchmark_seed_{args.seed}.csv"
    )
    df_acc.to_csv(acc_path, index=False)

    df_time = pd.DataFrame(step_rows)
    df_tot = pd.DataFrame(
        [
            {
                "Step": "Total",
                "Heads Pruned": "All",
                "Time_Gnorm_sec": total_sec,
                "Score_Time_sec": df_time["Score_Time_sec"].sum(),
                "Prune_Time_sec": df_time["Prune_Time_sec"].sum(),
                "Eval_Time_sec": df_time["Eval_Time_sec"].sum(),
                "Accuracy_Gnorm_SinglePass": accs[-1],
            }
        ]
    )
    df_time = pd.concat([df_time, df_tot], ignore_index=True)
    time_path = os.path.join(
        args.output_dir, f"XLM_ROBERTA_mnli_singlepass_timing_seed_{args.seed}.csv"
    )
    df_time.to_csv(time_path, index=False)
    print(f"Saved: {acc_path}\nSaved: {time_path}")

    del model
    clear_memory()

    if not args.skip_vram:
        df_vram = benchmark_step0_memory_and_speed(
            cfg, tokenizer, ds, args.seed, args.batch_size, args.num_samples, device
        )
        vram_path = os.path.join(
            args.output_dir, f"XLM_ROBERTA_mnli_step0_vram_seed_{args.seed}.csv"
        )
        df_vram.to_csv(vram_path, index=False)
        print(f"Saved: {vram_path}")


if __name__ == "__main__":
    main()
