# Michaelis–Menten accuracy repeats · Table 2

Run from the repository root. The script reads `MMReaction/data/teacher/observations.npz` and the initial compositions from `MMReaction/data/kd/teacher_queries.npz`. Each repeat generates its own teacher predictions, HMM and student. All files created by the script stay under `--out`.

```bash
# Quick functional check. One epoch per network, two dense contexts, seed 42.
python Supplementary/02_Accuracy_Benchmarks/mm/run_mm_accuracy_repeats.py --out results/mm-smoke --smoke

# Full three-seed study. The same command resumes an interrupted run.
python Supplementary/02_Accuracy_Benchmarks/mm/run_mm_accuracy_repeats.py --out results/mm-table2

# Re-evaluate completed models in that output directory.
python Supplementary/02_Accuracy_Benchmarks/mm/run_mm_accuracy_repeats.py --out results/mm-table2 --evaluate-only
```

The full run is CPU-intensive and stores several GB of intermediate arrays and checkpoints. Add `--seed 42`, `--seed 142` or `--seed 242` to run one repeat at a time. Use a separate output directory for the smoke test. Resume only your own trusted run directories because the checkpoints contain serialized scalers.

| Stage | Full protocol |
|---|---|
| Teacher | 50 initial conditions × 1,000 observations, batch size 64, up to 3,000 epochs. Select the minimum training loss with early stopping after 500 epochs without improvement. |
| HMM | 250 initial conditions × 5,000 queries. Global differencing gives 1,249,999 rows. The original fallback treats them as one sequence when the individual lengths fail to sum to this count. |
| Student | One residual block, 500 epochs, batch size 512, output and hidden coefficients of 0.7 and 0.3. Phase emphasis and power are both 7. |
| QSSA | Deterministic reduced equations solved with Radau and cross-checked with BDF. |

The bundled `eval_common.npz` contains the fixed physical reference at 1,001 logarithmic cell midpoints between $10^{-8}$ and $10^2$ s for 24 test compositions. The three boundary columns correspond to sustained 0.5%, 1% and 2% total-QSSA criteria. Table 2 uses the middle column and raw signed product predictions. Average squared errors over time within each condition, then across conditions, and take the square root.

Compare `macro_rmse` and `full_rmse` in `metrics.csv` with the MMReaction rows of `Source_Data/Tables/Table_2_RMSE_by_seed.csv`. The reported mean and sample SD refer to the three full pipeline fits. The deterministic QSSA score has no training-run SD. Smoke-test results only check that the stages run.
