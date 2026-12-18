# Changelog

## v2026.09

- **Single-pass Greedy-Gnorm scoring & $1/B$ normalization**: Removed the redundant per-layer forward/backward loop so Greedy-Gnorm executes in $O(NB)$ single-pass complexity, and normalized accumulated head gradient norms by the mini-batch count $B$ to match the manuscript equations.
- **Shared utilities (`pruning_utils.py`)**: Centralized model/task configurations, head importance scoring, evaluation, fine-tuning, and deterministic seeding (`set_seed`).
- **4-seed post-pruning fine-tuning (`finetune_baselines.py`)**: Added 4-seed (`111, 222, 333, 555`) post-pruning fine-tuning across BERT, RoBERTa, and XLM-RoBERTa, including unpruned `0%` controls and SST-2 Dynamic Taylor Importance fine-tuning (`experiments_results/finetune/finetune_4seed_summary.csv`).
- **4-seed Appendix A ablations**: Added full-trajectory Q/K/V gradient-norm ablation (`ggnorm_qkv_ablation.py`) and leave-one-out head removal correlation (`eval_removal_correlation.py`) averaged over seeds `111, 222, 333, 555`.
- **Timing benchmark (`benchmark_timing_memory.py`)**: Added single-pass wall-clock runtime and scoring-vs-evaluation breakdown on XLM-RoBERTa (MNLI).
- **Per-run deterministic seeding**: Added `set_seed(SEED)` at the start of every `run_pruning()` call in `bert-glue.py`, `roberta-glue.py`, `xlmroberta-glue.py`, and `albert-glue.py`.
- **Documentation, defaults & cleanup**: Updated `README.md` (removed nonexistent script reference, aligned seed examples/defaults to `555`, documented 4-seed protocol), added `scipy>=1.10` to `requirements.txt`, and removed unused intermediate/superseded CSVs.

## v2026.08

- **Dynamic & static GLUE pruning benchmarks**: Added standalone dynamic pruning scripts (`bert-glue.py`, `albert-glue.py`, `roberta-glue.py`, `xlmroberta-glue.py`), Attention Entropy baselines (`*-ae-glue.py`), static one-shot baselines (`static-glue/*_static.py`), and per-step timing logs (`experiments_results/glue/*_*_timing_*.csv`).
- **Gnorm aggregation variants**: Added `ggnorm-variants.py` and `plot_ggnorm_variants.py` comparing Product, Sum, and Max aggregation on BERT (SST-2 and MNLI).
- **Post-pruning fine-tuning & figure/table generation**: Added legacy fine-tuning scripts (`*-glue-finetune-all.py`), trajectory and head-mask plotting scripts (`plot_all_static_dynamic_glue.py`, `generate_sst2_final_solutions.py`), and LaTeX table generators (`generate_glue_results_table.py`, `generate_finetune_table.py`, `generate_timing_table.py`).
