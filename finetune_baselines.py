"""Run dense (0%-pruned) fine-tuning controls and Dynamic Taylor post-pruning fine-tuning baselines."""

import argparse
import copy
import os

import pandas as pd
import torch
from textpruner import TransformerPruner

from pruning_utils import (
    clear_memory,
    evaluate_accuracy,
    finetune_model,
    get_new_head_mask_basedonscore,
    get_taylor_scores,
    load_model_and_data,
    set_seed,
)


def run_dense_control(model_key, task_key, args, device):
    cfg, tokenizer, model, ds = load_model_and_data(
        model_key, task_key, output_attentions=False
    )
    acc_dense = evaluate_accuracy(ds, model, tokenizer, cfg, device=device, batch_size=128)
    print(f"[Dense Control] {cfg['display_model']} {task_key.upper()} before FT: {acc_dense*100:.2f}%")
    epoch_accs = finetune_model(
        ds,
        model,
        tokenizer,
        cfg,
        seed=args.seed,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        device=device,
    )
    acc_after = epoch_accs[-1]
    row = {
        "Model": cfg["display_model"],
        "Task": task_key,
        "Method": "Dense_Control",
        "Seed": args.seed,
        "Prune_Steps": 0,
        "Prune_Ratio": "0.0%",
        "Finetune_Epochs": args.epochs,
        "LR": args.lr,
        "Acc_Dense": acc_dense,
        "Acc_Before_FT": acc_dense,
        "Acc_After_FT": acc_after,
        "Recovery_Gain": acc_after - acc_dense,
        "Epoch1_Acc": epoch_accs[0] if len(epoch_accs) > 0 else acc_after,
        "Epoch2_Acc": epoch_accs[1] if len(epoch_accs) > 1 else acc_after,
        "Epoch3_Acc": epoch_accs[2] if len(epoch_accs) > 2 else acc_after,
    }
    out_csv = os.path.join(
        args.output_dir,
        f"{cfg['file_prefix']}_{task_key}_dense_control_summary_seed_{args.seed}.csv",
    )
    pd.DataFrame([row]).to_csv(out_csv, index=False)
    print(f"Saved: {out_csv}")
    del model
    clear_memory()


def run_taylor_ft(model_key, task_key, milestones, args, device):
    cfg, tokenizer, model, ds = load_model_and_data(
        model_key, task_key, output_attentions=True
    )
    acc_dense = evaluate_accuracy(ds, model, tokenizer, cfg, device=device, batch_size=128)
    print(f"[TAYLOR FT] {cfg['display_model']} {task_key.upper()} step 0 acc: {acc_dense:.4f}")

    max_step = max(milestones)
    milestone_set = set(milestones)
    head_mask = torch.ones(12, 12)
    accs = [acc_dense]
    snapshots = {}

    for step in range(1, max_step + 1):
        scores = get_taylor_scores(
            ds,
            model,
            tokenizer,
            cfg,
            head_mask,
            batch_size=128,
            num_samples=1000,
            seed=args.seed,
            device=device,
        )
        head_mask = get_new_head_mask_basedonscore(head_mask, scores)

        pruner = TransformerPruner(model)
        pruner.prune(head_mask=head_mask, save_model=False)
        acc = evaluate_accuracy(ds, model, tokenizer, cfg, device=device, batch_size=128)
        accs.append(acc)
        print(f"[TAYLOR FT] step {step:3d}/{max_step} | acc: {acc:.4f}")

        if step in milestone_set:
            model_cpu = copy.deepcopy(model).cpu()
            snapshots[step] = (acc, model_cpu)
            model.to(device)

    traj_csv = os.path.join(
        args.output_dir,
        f"{cfg['file_prefix']}_{task_key}_taylor_finetune_traj_seed_{args.seed}_{max_step}.csv",
    )
    pd.DataFrame({"Heads_Pruned": list(range(max_step + 1)), "Accuracy_taylor": accs}).to_csv(
        traj_csv, index=False
    )
    print(f"Saved trajectory: {traj_csv}")

    del model
    clear_memory()

    summary_rows = []
    for step in sorted(milestones):
        acc_before, snap_model = snapshots[step]
        print(
            f"\n--- Fine-tuning {cfg['display_model']} {task_key.upper()} (taylor, "
            f"{step} heads pruned, before FT={acc_before*100:.2f}%) ---"
        )
        epoch_accs = finetune_model(
            ds,
            snap_model,
            tokenizer,
            cfg,
            seed=args.seed,
            epochs=args.epochs,
            lr=args.lr,
            batch_size=args.batch_size,
            device=device,
        )
        acc_after = epoch_accs[-1]
        row = {
            "Model": cfg["display_model"],
            "Task": task_key,
            "Method": "taylor",
            "Seed": args.seed,
            "Prune_Steps": step,
            "Prune_Ratio": f"{(step / 144.0) * 100:.1f}%",
            "Finetune_Epochs": args.epochs,
            "LR": args.lr,
            "Acc_Dense": acc_dense,
            "Acc_Before_FT": acc_before,
            "Acc_After_FT": acc_after,
            "Recovery_Gain": acc_after - acc_before,
            "Epoch1_Acc": epoch_accs[0] if len(epoch_accs) > 0 else acc_after,
            "Epoch2_Acc": epoch_accs[1] if len(epoch_accs) > 1 else acc_after,
            "Epoch3_Acc": epoch_accs[2] if len(epoch_accs) > 2 else acc_after,
        }
        summary_rows.append(row)
        out_csv = os.path.join(
            args.output_dir,
            f"{cfg['file_prefix']}_{task_key}_taylor_finetune_summary_seed_{args.seed}_{step}.csv",
        )
        pd.DataFrame([row]).to_csv(out_csv, index=False)
        print(f"Saved: {out_csv}")
        del snap_model
        clear_memory()

    combined_csv = os.path.join(
        args.output_dir,
        f"{cfg['file_prefix']}_{task_key}_taylor_finetune_all_seed_{args.seed}.csv",
    )
    pd.DataFrame(summary_rows).to_csv(combined_csv, index=False)
    print(f"Saved combined summary: {combined_csv}")


def main():
    parser = argparse.ArgumentParser(
        description="Run dense (0%-pruned) fine-tuning controls and Dynamic Taylor post-pruning fine-tuning"
    )
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["dense_control", "taylor_ft"],
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=["bert", "roberta", "xlmroberta"],
    )
    parser.add_argument(
        "--task",
        type=str,
        required=True,
        choices=["sst2", "mnli", "qnli", "qqp"],
    )
    parser.add_argument("--seed", type=int, default=999)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--milestones", type=str, default="72,108,120")
    parser.add_argument("--output_dir", type=str, default="experiments_results/finetune")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    milestones = [int(x.strip()) for x in args.milestones.split(",") if x.strip()]

    if args.mode == "dense_control":
        run_dense_control(args.model, args.task, args, device)
    elif args.mode == "taylor_ft":
        run_taylor_ft(args.model, args.task, milestones, args, device)


if __name__ == "__main__":
    main()
