"""Aggregate 4-seed post-pruning fine-tuning CSVs and print Table 2 (SST-2) and Table D7 (all tasks)."""

import csv
import math
import os

SEEDS = ("111", "222", "333", "555")

SST2_MODELS = [
    ("BERT", "BERT"),
    ("RoBERTa", "ROBERTA"),
    ("XLM-RoBERTa", "XLM_ROBERTA"),
]

ALL_CONFIGS = [
    ("BERT", "BERT", "sst2"),
    ("BERT", "BERT", "mnli"),
    ("BERT", "BERT", "qnli"),
    ("RoBERTa", "ROBERTA", "sst2"),
    ("RoBERTa", "ROBERTA", "mnli"),
    ("RoBERTa", "ROBERTA", "qnli"),
    ("XLM-RoBERTa", "XLM_ROBERTA", "sst2"),
    ("XLM-RoBERTa", "XLM_ROBERTA", "mnli"),
    ("XLM-RoBERTa", "XLM_ROBERTA", "qqp"),
]

MILESTONES = [
    (72, "50.0%"),
    (108, "75.0%"),
    (120, "83.3%"),
]

# Deterministic pruned model sizes (MB, reduction %) from Table 2 / Table D8
DEFAULT_MODEL_SIZES = {
    "BERT": {
        0: (417.65, 0.0),
        72: (363.59, 12.94),
        108: (336.57, 19.41),
        120: (327.56, 21.57),
    },
    "RoBERTa": {
        0: (475.49, 0.0),
        72: (421.44, 11.37),
        108: (394.41, 17.05),
        120: (385.40, 18.95),
    },
    "XLM-RoBERTa": {
        0: (1060.66, 0.0),
        72: (1006.61, 5.10),
        108: (979.58, 7.64),
        120: (970.57, 8.49),
    },
}


def _read_first_row(path):
    with open(path, newline="", encoding="utf-8") as fp:
        return next(csv.DictReader(fp))


def _mean_sd(vals):
    n = len(vals)
    if n == 0:
        return 0.0, 0.0
    m = sum(vals) / n
    if n == 1:
        return m, 0.0
    var = sum((x - m) ** 2 for x in vals) / (n - 1)
    return m, math.sqrt(var)


def _fmt_pct(mean_val, sd_val, signed=False):
    m = mean_val * 100.0
    s = sd_val * 100.0
    sign = "+" if (signed and m >= 0) else ""
    return f"{sign}{m:.2f} ± {s:.2f}%"


def _load_size_data(finetune_dir):
    size_csv_path = os.path.join(finetune_dir, "model_size_summary.csv")
    if not os.path.exists(size_csv_path):
        return DEFAULT_MODEL_SIZES
    size_data = {}
    with open(size_csv_path, newline="", encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            m_name = row["Model"]
            h_pruned = int(row["Heads_Pruned"])
            size_data.setdefault(m_name, {})[h_pruned] = (
                float(row["Size_MB"]),
                float(row["Size_Reduction_Pct"]),
            )
    return size_data


def _aggregate_seed_files(paths):
    rows = [_read_first_row(p) for p in paths if os.path.exists(p)]
    if not rows:
        return None
    dense_m, dense_s = _mean_sd([float(r["Acc_Dense"]) for r in rows])
    pre_m, pre_s = _mean_sd([float(r["Acc_Before_FT"]) for r in rows])
    post_m, post_s = _mean_sd([float(r["Acc_After_FT"]) for r in rows])
    gain_m, gain_s = _mean_sd([float(r["Recovery_Gain"]) for r in rows])
    return {
        "n": len(rows),
        "dense": (dense_m, dense_s),
        "pre": (pre_m, pre_s),
        "post": (post_m, post_s),
        "gain": (gain_m, gain_s),
    }


def generate_sst2_rows(finetune_dir="experiments_results/finetune", seeds=SEEDS):
    """Build 4-seed SST-2 rows (Table 2: Greedy-Gnorm vs Dynamic Taylor + 0% controls + size)."""
    size_data = _load_size_data(finetune_dir)
    records = []
    for display_name, prefix in SST2_MODELS:
        # 0% Dense control
        ctrl_paths = [
            os.path.join(finetune_dir, f"{prefix}_sst2_dense_control_summary_seed_{s}.csv")
            for s in seeds
        ]
        ctrl = _aggregate_seed_files(ctrl_paths)
        size_mb, _ = size_data.get(display_name, {}).get(0, (0.0, 0.0))
        if ctrl:
            records.append({
                "Model": display_name,
                "Heads (Ratio)": "0 (0.0%)",
                "Gnorm Pre-FT": _fmt_pct(*ctrl["pre"]),
                "Gnorm Post-FT": _fmt_pct(*ctrl["post"]),
                "Taylor Pre-FT": _fmt_pct(*ctrl["pre"]),
                "Taylor Post-FT": _fmt_pct(*ctrl["post"]),
                "Size (MB)": f"{size_mb:.2f}",
                "Size Red.": "---",
            })

        for heads, ratio_str in MILESTONES:
            g_paths = [
                os.path.join(finetune_dir, f"{prefix}_sst2_gnorm_finetune_summary_seed_{s}_{heads}.csv")
                for s in seeds
            ]
            t_paths = [
                os.path.join(finetune_dir, f"{prefix}_sst2_taylor_finetune_summary_seed_{s}_{heads}.csv")
                for s in seeds
            ]
            g = _aggregate_seed_files(g_paths)
            t = _aggregate_seed_files(t_paths)
            pruned_mb, red_pct = size_data.get(display_name, {}).get(heads, (0.0, 0.0))
            records.append({
                "Model": display_name,
                "Heads (Ratio)": f"{heads} ({ratio_str})",
                "Gnorm Pre-FT": _fmt_pct(*g["pre"]) if g else "N/A",
                "Gnorm Post-FT": _fmt_pct(*g["post"]) if g else "N/A",
                "Taylor Pre-FT": _fmt_pct(*t["pre"]) if t else "N/A",
                "Taylor Post-FT": _fmt_pct(*t["post"]) if t else "N/A",
                "Size (MB)": f"{pruned_mb:.2f}",
                "Size Red.": f"-{red_pct:.2f}%",
            })
    return records


def generate_all_tasks_rows(finetune_dir="experiments_results/finetune", seeds=SEEDS):
    """Build 4-seed rows across all 9 model-task configurations (Table D7)."""
    records = []
    for display_name, prefix, task in ALL_CONFIGS:
        # 0% Dense control
        ctrl_paths = [
            os.path.join(finetune_dir, f"{prefix}_{task}_dense_control_summary_seed_{s}.csv")
            for s in seeds
        ]
        ctrl = _aggregate_seed_files(ctrl_paths)
        if ctrl:
            records.append({
                "Model": display_name,
                "Task": task.upper().replace("SST2", "SST-2"),
                "Heads": "0",
                "Ratio": "0.0%",
                "Before Pruning": f"{ctrl['dense'][0] * 100:.2f}%",
                "After Pruning": _fmt_pct(*ctrl["pre"]),
                "Post-FT": _fmt_pct(*ctrl["post"]),
                "Recovery Gain": _fmt_pct(*ctrl["gain"], signed=True),
            })

        for heads, ratio_str in MILESTONES:
            g_paths = [
                os.path.join(finetune_dir, f"{prefix}_{task}_gnorm_finetune_summary_seed_{s}_{heads}.csv")
                for s in seeds
            ]
            g = _aggregate_seed_files(g_paths)
            if g:
                records.append({
                    "Model": display_name,
                    "Task": task.upper().replace("SST2", "SST-2"),
                    "Heads": str(heads),
                    "Ratio": ratio_str,
                    "Before Pruning": f"{g['dense'][0] * 100:.2f}%",
                    "After Pruning": _fmt_pct(*g["pre"]),
                    "Post-FT": _fmt_pct(*g["post"]),
                    "Recovery Gain": _fmt_pct(*g["gain"], signed=True),
                })
    return records


def generate_finetune_df(finetune_dir="experiments_results/finetune", seeds=SEEDS):
    """Return SST-2 4-seed table as a pandas DataFrame (if pandas is installed) or list of dicts."""
    rows = generate_sst2_rows(finetune_dir=finetune_dir, seeds=seeds)
    try:
        import pandas as pd
        return pd.DataFrame(rows)
    except ImportError:
        return rows


def _print_table(title, rows):
    if not rows:
        print(f"{title}: no records found.")
        return
    cols = list(rows[0].keys())
    widths = {c: max(len(c), max(len(str(r[c])) for r in rows)) for c in cols}
    line = "=" * (sum(widths.values()) + 3 * (len(cols) - 1))
    print(line)
    print(title)
    print(line)
    print(" | ".join(f"{c:<{widths[c]}}" for c in cols))
    print("-" * len(line))
    for r in rows:
        print(" | ".join(f"{str(r[c]):<{widths[c]}}" for c in cols))
    print(line)


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    ft_dir = os.path.join(base_dir, "experiments_results", "finetune")
    _print_table("TABLE 2: POST-PRUNING FINE-TUNING ON SST-2 (4-RUN MEAN ± SAMPLE SD)", generate_sst2_rows(ft_dir))
    print()
    _print_table("TABLE D7: POST-PRUNING FINE-TUNING ACROSS ALL GLUE TASKS (4-RUN MEAN ± SAMPLE SD)", generate_all_tasks_rows(ft_dir))
