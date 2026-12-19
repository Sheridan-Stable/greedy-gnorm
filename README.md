# Greedy-Gnorm: A Gradient Matrix Norm-Based Method for Attention Head Pruning

This repository contains computer code for reproducing the numerical results described in the manuscript “Greedy-Gnorm: A Gradient Matrix Norm-Based Method for Attention Head Pruning” (currently under review with Machine Learning - Springer Nature).

---

## Quickstart

We recommend **Python 3.9+** and a **CUDA-enabled NVIDIA GPU** for running pruning and fine-tuning experiments.

```bash
git clone https://github.com/Sheridan-Stable/greedy-gnorm.git
cd greedy-gnorm

conda create -n prune python=3.9 -y
conda activate prune
pip install -r requirements.txt
```

---

## Running Experiments

All experiment scripts run from the repository root. Pass `--seed <SEED>` to set random seeds (default: `555`). Four-run manuscript results average seeds `111, 222, 333, 555`.

### 1. Dynamic Head Pruning (Greedy-Gnorm & Baselines)

Runs Greedy-Gnorm (using single-pass mini-batch gradients normalized by batch count $B$), Taylor Importance, and Self-Attention Attribution:

```bash
python bert-glue.py          # BERT (SST-2, MNLI, QNLI)
python albert-glue.py        # ALBERT (SST-2, MNLI, QNLI)
python roberta-glue.py       # RoBERTa (SST-2, MNLI, QNLI)
python xlmroberta-glue.py    # XLM-RoBERTa (SST-2, MNLI, QQP)
```

-> **Output:** `experiments_results/glue/`

### 2. Attention Entropy Baseline

```bash
python bert-ae-glue.py
python albert-ae-glue.py
python roberta-ae-glue.py
python xlmroberta-ae-glue.py
```

-> **Output:** `experiments_results/glue/AE/`

### 3. Static Pruning Baselines

One-shot importance scoring at step 0:

```bash
python static-glue/bert_static.py
python static-glue/albert_static.py
python static-glue/roberta_static.py
python static-glue/xlmroberta_static.py
```

-> **Output:** `static-glue/experiments_results/`

### 4. Post-Pruning Fine-Tuning

Evaluates 4-run (seeds `111, 222, 333, 555`) post-pruning fine-tuning recovery across unpruned `0%` controls, Greedy-Gnorm (`50%`, `75%`, `83.3%` pruned heads across all 9 model-task configurations), and Dynamic Taylor Importance (`SST-2`), using `finetune_baselines.py` with `pruning_utils.py`:

```bash
python finetune_baselines.py --mode dense_control --model bert --task sst2 --seed 555
python finetune_baselines.py --mode gnorm_ft --model bert --task sst2 --milestones 72,108,120 --seed 555
python finetune_baselines.py --mode taylor_ft --model bert --task sst2 --milestones 72,108,120 --seed 555
```

Legacy single-run convenience scripts (`bert-glue-finetune-all.py`, `roberta-glue-finetune-all.py`, `xlmroberta-glue-finetune-all.py`) are also retained.

-> **Output:** `experiments_results/finetune/` (aggregated 4-seed table in `finetune_4seed_summary.csv`)

### 5. Gnorm Aggregation Variants & Q/K/V Ablation

Compares aggregation variants (`Product`, `Sum`, `Max`) and individual Q/K/V gradient-norm projections (`G_Q`, `G_K`, `G_V`) on BERT (SST-2 and MNLI); 4-run manuscript results average seeds `111, 222, 333, 555`:

```bash
python ggnorm_qkv_ablation.py --tasks sst2,mnli --variants product,sum,max,q,k,v --seed 555
```

The legacy 3-variant script (`ggnorm-variants.py`) from `v2026.08` is also retained.

-> **Output:** `experiments_results/ablation/`

### 6. Timing Benchmark

Benchmarks single-pass Greedy-Gnorm wall-clock runtime and scoring vs. evaluation breakdown against Taylor Importance and Self-Attention Attribution on XLM-RoBERTa (MNLI):

```bash
python benchmark_timing_memory.py --seed 555
```

-> **Output:** `experiments_results/timing/` (`XLM_ROBERTA_mnli_singlepass_timing_seed_555.csv` backs the Appendix C breakdown)

### 7. Leave-One-Out Head Removal Correlation

Evaluates rank correlation between head importance scores and empirical leave-one-out head removal perturbations (cross-entropy loss change and logit shift) across BERT, RoBERTa, and XLM-RoBERTa; 4-run manuscript results average seeds `111, 222, 333, 555`:

```bash
python eval_removal_correlation.py --seed 555
```

-> **Output:** `experiments_results/ablation/removal_correlation/`

---

## Generating Figures & Tables

Precomputed CSVs in `experiments_results/` allow reproducing all plots and LaTeX tables without re-running pruning.

### Figures

```bash
python plot_all_static_dynamic_glue.py   # Dynamic vs. Static pruning trajectories
python plot_ggnorm_variants.py           # Aggregation variants & Q/K/V ablation
python generate_sst2_final_solutions.py  # SST-2 head retention masks
```

-> **Output:** `figures/` (saved as `.pdf` and `.png`)

### Tables

```bash
python generate_glue_results_table.py            # Dynamic benchmark results
python generate_finetune_table.py                # Post-pruning fine-tuning recovery
python generate_timing_table.py                  # Wall-clock execution timing
```

-> **Output:** Printed directly to `stdout`

Additional summary tables are saved directly as CSVs: `experiments_results/ablation/removal_correlation/removal_correlation_summary.csv` (Table A2) and `experiments_results/glue/*_timing_seed_555.csv` (Table C6).

---

## Questions and Feedback

Post technical questions as an [issue](https://github.com/Sheridan-Stable/greedy-gnorm/issues) or start a [discussion](https://github.com/Sheridan-Stable/greedy-gnorm/discussions).

---

## Citation

```bibtex
@article{Ahmed202x,
  title={Greedy-Gnorm: A Gradient Matrix Norm-Based Method for Attention Head Pruning},
  author={Ahmed, Zeyad and Guo, Yuxi and Sheridan, Paul and Farooque, Aitazaz A.},
  journal={xxxxx},
  year={202x}
}
```
