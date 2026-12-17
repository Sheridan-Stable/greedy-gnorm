"""Run dense (0%-pruned) fine-tuning controls and Dynamic Taylor / Greedy-Gnorm post-pruning fine-tuning."""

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
    get_gnorm_scores_singlepass,
    get_new_head_mask_basedonscore,
    get_taylor_scores,
    load_model_and_data,
    set_seed,
)


def _check_glue_parity(cfg, task_key, seed, step, acc_val, col_name):
    """Compare milestone pre-FT accuracy against the corresponding GLUE benchmark CSV if present."""
    ref_csv = os.path.join(
        "experiments_results", "glue", f"{cfg['file_prefix']}_{task_key}_benchmark_seed_{seed}.csv"
    )
    if not os.path.exists(ref_csv):
        return None
    df_ref = pd.read_csv(ref_csv)
    if col_name not in df_ref.columns or step >= len(df_ref):
        return None
    ref_acc = float(df_ref.loc[step, col_name])
    diff = abs(acc_val - ref_acc)
    tag = "PASS" if diff < 1e-12 else "DIFF"
    print(
        f"  [PARITY {tag}] {cfg['display_model']} {task_key.upper()} seed={seed} step={step} "
        f"({col_name}): pre_ft={acc_val:.8f} vs glue_csv={ref_acc:.8f} (diff={diff:.2e})"
    )
    return diff


def run_dense_control(model_key, task_key, args, device):
    set_seed(args.seed)
    cfg, tokenizer, model, ds = load_model_and_data(
        model_key, task_key, output_attentions=False
    )
    out_csv = os.path.join(
        args.output_dir,
        f"{cfg['file_prefix']}_{task_key}_dense_control_summary_seed_{args.seed}.csv",
    )
    if args.skip_existing and os.path.exists(out_csv):
        print(f"[SKIP] Already exists: {out_csv}")
        del model
        clear_memory()
        return

    acc_dense = evaluate_accuracy(ds, model, tokenizer, cfg, device=device, batch_size=128)
    print(f"[Dense Control] {cfg['display_model']} {task_key.upper()} seed={args.seed} before FT: {acc_dense*100:.2f}%")
    set_seed(args.seed)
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
    pd.DataFrame([row]).to_csv(out_csv, index=False)
    print(f"Saved: {out_csv}")
    del model
    clear_memory()


def _run_pruned_ft(model_key, task_key, milestones, method, args, device):
    set_seed(args.seed)
    output_attentions = method == "taylor"
    cfg, tokenizer, model, ds = load_model_and_data(
        model_key, task_key, output_attentions=output_attentions
    )

    if args.skip_existing and all(
        os.path.exists(
            os.path.join(
                args.output_dir,
                f"{cfg['file_prefix']}_{task_key}_{method}_finetune_summary_seed_{args.seed}_{s}.csv",
            )
        )
        for s in milestones
    ):
        print(f"[SKIP] All milestone summaries already exist for {cfg['file_prefix']} {task_key} {method} seed={args.seed}")
        del model
        clear_memory()
        return

    acc_dense = evaluate_accuracy(ds, model, tokenizer, cfg, device=device, batch_size=128)
    tag = method.upper()
    print(f"[{tag} FT] {cfg['display_model']} {task_key.upper()} seed={args.seed} step 0 acc: {acc_dense:.4f}")

    max_step = max(milestones)
    milestone_set = set(milestones)
    head_mask = torch.ones(12, 12)
    accs = [acc_dense]
    snapshots = {}

    for step in range(1, max_step + 1):
        if method == "gnorm":
            scores = get_gnorm_scores_singlepass(
                ds,
                model,
                tokenizer,
                cfg,
                head_mask,
                variant="product",
                batch_size=128,
                num_samples=1000,
                seed=args.seed,
                device=device,
            )
        elif method == "taylor":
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
        else:
            raise ValueError(f"Unsupported pruning method: {method}")

        head_mask = get_new_head_mask_basedonscore(head_mask, scores)
        pruner = TransformerPruner(model)
        pruner.prune(head_mask=head_mask, save_model=False)

        if (not args.eval_milestones_only) or (step in milestone_set):
            acc = evaluate_accuracy(ds, model, tokenizer, cfg, device=device, batch_size=128)
            accs.append(acc)
            print(f"[{tag} FT] step {step:3d}/{max_step} | acc: {acc:.4f}")
            if step in milestone_set:
                col_name = "Accuracy_Gnorm" if method == "gnorm" else "Accuracy_Taylor"
                _check_glue_parity(cfg, task_key, args.seed, step, acc, col_name)
                model_cpu = copy.deepcopy(model).cpu()
                snapshots[step] = (acc, model_cpu)
                if step < max_step:
                    model.to(device)

    if not args.eval_milestones_only:
        traj_col = "Accuracy_Gnorm" if method == "gnorm" else "Accuracy_taylor"
        traj_csv = os.path.join(
            args.output_dir,
            f"{cfg['file_prefix']}_{task_key}_{method}_finetune_traj_seed_{args.seed}_{max_step}.csv",
        )
        pd.DataFrame({"Heads_Pruned": list(range(max_step + 1)), traj_col: accs}).to_csv(
            traj_csv, index=False
        )
        print(f"Saved trajectory: {traj_csv}")

    del model
    clear_memory()

    summary_rows = []
    for step in sorted(milestones):
        acc_before, snap_model = snapshots[step]
        print(
            f"\n--- Fine-tuning {cfg['display_model']} {task_key.upper()} ({method}, seed={args.seed}, "
            f"{step} heads pruned, before FT={acc_before*100:.2f}%) ---"
        )
        set_seed(args.seed)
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
            "Method": method,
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
            f"{cfg['file_prefix']}_{task_key}_{method}_finetune_summary_seed_{args.seed}_{step}.csv",
        )
        pd.DataFrame([row]).to_csv(out_csv, index=False)
        print(f"Saved: {out_csv}")
        del snap_model
        clear_memory()

    if len(summary_rows) > 1:
        combined_csv = os.path.join(
            args.output_dir,
            f"{cfg['file_prefix']}_{task_key}_{method}_finetune_all_seed_{args.seed}.csv",
        )
        pd.DataFrame(summary_rows).to_csv(combined_csv, index=False)
        print(f"Saved combined summary: {combined_csv}")


def run_taylor_ft(model_key, task_key, milestones, args, device):
    _run_pruned_ft(model_key, task_key, milestones, "taylor", args, device)


def run_gnorm_ft(model_key, task_key, milestones, args, device):
    _run_pruned_ft(model_key, task_key, milestones, "gnorm", args, device)


def main():
    parser = argparse.ArgumentParser(
        description="Run dense (0%-pruned) controls and Dynamic Taylor / Greedy-Gnorm post-pruning fine-tuning"
    )
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["dense_control", "taylor_ft", "gnorm_ft"],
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
    parser.add_argument("--seed", type=int, default=555)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--milestones", type=str, default="72,108,120")
    parser.add_argument("--output_dir", type=str, default="experiments_results/finetune")
    parser.add_argument(
        "--eval_milestones_only",
        action="store_true",
        help="Evaluate validation accuracy only at step 0 and target milestones during pruning",
    )
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="Skip run if target summary CSV(s) already exist",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    milestones = [int(x.strip()) for x in args.milestones.split(",") if x.strip()]

    if args.mode == "dense_control":
        run_dense_control(args.model, args.task, args, device)
    elif args.mode == "taylor_ft":
        run_taylor_ft(args.model, args.task, milestones, args, device)
    elif args.mode == "gnorm_ft":
        run_gnorm_ft(args.model, args.task, milestones, args, device)


if __name__ == "__main__":
    main()
