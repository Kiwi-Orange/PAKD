# Explicit Michaelis–Menten field · Supplementary pilot

The main PAKD student predicts concentrations directly. This separate pilot learns an autonomous two-state field with known conservation laws and $P'=C$. A 128-unit network predicts the association and complex-loss coefficients. The solver advances $C/\min(E_T,S_T)$ and $P/S_T$.

Run from the repository root. The input files are bundled under `MMReaction/data/kd`. The common verification command accepts `--data` for consistency and needs no external figure data for this pilot.

```bash
# Functional check with five paired updates, one seed and one evaluation condition
python Supplementary/08_Vector_Field/verify.py --data Source_Data --out results/field-check

# Full pilot in a new output directory
python Supplementary/08_Vector_Field/train.py --out results/field
python Supplementary/08_Vector_Field/evaluate.py --result-dir results/field
```

Training extracts 50 evenly spaced indices from the 250 stored teacher trajectories in `teacher_queries.npz`. The posterior sequence starts at the second sample of the concatenated data. Intervals always stay within one trajectory. The uniform and phase-weighted fits use paired initializations and minibatches for seeds 42, 142 and 242. Each fit uses 2,000 Adam updates and selects a checkpoint by held-out increment loss.

Evaluation checks the analytical Jacobian, integrates the six fits and physical field at three held-out initial compositions, and records accuracy and solver work. The 126 primary solves span RK45 and Radau at three relative tolerances. The main interval is $10^{-8}$ to 1 s. Macro errors use times from $10^{-3}$ s onward. An additional implicit check extends to 100 s.

Read `solver_metrics.csv` and `matched_accuracy.csv` before interpreting `spectrum_metrics.csv`. The learned fields missed both the 1% and 2% error thresholds in the reported pilot. The measurements therefore leave solver savings at matched accuracy unresolved. The smoke-test plot is only a functional diagnostic.
