"""Ablation study comparing individual Q/K/V gradient-norm projections (G_Q, G_K, G_V) against aggregation variants on BERT."""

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
    load_model_and_data,
    set_seed,
    sync_time,
)


def run_variant(task_key, variant, eval_steps, args, device):
    set_seed(args.seed)
    cfg, tokenizer, model, ds = load_model_and_data(
        "bert", task_key, output_attentions=False
    )
    head_mask = torch.ones(12, 12)
    records = {}

    if 0 in eval_steps:
        acc0 = evaluate_accuracy(ds, model, tokenizer, cfg, device=device, batch_size=args.batch_size)
        records[0] = acc0
        print(f"[BERT-{task_key.upper()} | {variant}] step   0/144 | acc: {acc0:.4f}")

    t0 = sync_time()
    for step in range(1, 145):
        scores = get_gnorm_scores_singlepass(
            ds,
            model,
            tokenizer,
            cfg,
            head_mask,
            variant=variant,
            batch_size=args.batch_size,
            num_samples=args.num_samples,
            seed=args.seed,
            device=device,
        )
        head_mask = get_new_head_mask_basedonscore(head_mask, scores)
        pruner = TransformerPruner(model)
        pruner.prune(head_mask=head_mask, save_model=False)

        if step in eval_steps:
            acc = evaluate_accuracy(
                ds, model, tokenizer, cfg, device=device, batch_size=args.batch_size
            )
            records[step] = acc
            print(f"[BERT-{task_key.upper()} | {variant}] step {step:3d}/144 | acc: {acc:.4f}")

    elapsed = sync_time() - t0
    print(f"[BERT-{task_key.upper()} | {variant}] completed in {elapsed:.1f}s")
    del model
    clear_memory()
    return records


def main():
    parser = argparse.ArgumentParser(
        description="Single-matrix Q/K/V gradient-norm ablation (G_Q, G_K, G_V) vs. aggregation variants on BERT"
    )
    parser.add_argument("--tasks", type=str, default="sst2,mnli")
    parser.add_argument("--variants", type=str, default="product,sum,max,q,k,v")
    parser.add_argument("--seed", type=int, default=999)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_samples", type=int, default=1000)
    parser.add_argument("--eval_every", type=int, default=1)
    parser.add_argument("--output_dir", type=str, default="experiments_results/ablation")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    eval_steps = sorted(
        set(range(0, 145, args.eval_every)) | {0, 36, 72, 108, 120, 144}
    )

    col_map = {
        "q": "Accuracy_Q",
        "k": "Accuracy_K",
        "v": "Accuracy_V",
        "product": "Accuracy_Product",
        "sum": "Accuracy_Sum",
        "max": "Accuracy_Max",
    }

    for task_key in tasks:
        table = {"Heads Pruned": eval_steps, "Prune Ratio": [f"{(s / 144.0) * 100:.1f}%" for s in eval_steps]}
        for var in variants:
            res = run_variant(task_key, var, set(eval_steps), args, device)
            table[col_map[var]] = [res[s] for s in eval_steps]

        df = pd.DataFrame(table)
        out_path = os.path.join(
            args.output_dir, f"BERT_{task_key}_qkv_ablation_seed_{args.seed}.csv"
        )
        df.to_csv(out_path, index=False)
        print(f"\nSaved: {out_path}")

        key_milestones = [0, 36, 72, 108, 120]
        df_key = df[df["Heads Pruned"].isin(key_milestones)]
        key_path = os.path.join(
            args.output_dir, f"BERT_{task_key}_qkv_ablation_milestones_seed_{args.seed}.csv"
        )
        df_key.to_csv(key_path, index=False)
        print(f"Saved milestones: {key_path}\n{df_key.to_string(index=False)}\n")


if __name__ == "__main__":
    main()
