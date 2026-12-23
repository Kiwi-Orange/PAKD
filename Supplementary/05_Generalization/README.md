# MM extrapolation and rate mismatch · Figures S11–S13

Run from the repository root with the extracted Source Data directory. The optional `--checkpoints` flag evaluates both archived networks on CPU and checks every saved slow-window prediction. Omit it to use the released predictions alone.

```bash
python Supplementary/05_Generalization/verify.py --data Source_Data --out results/mm-generalization --checkpoints
```

| Figure | Inputs | Calculation |
|---|---|---|
| S11 | 120 initial states | Four initial-condition directions, three nonzero distances and boundary and in-range controls. The 24 boundary states enter S13 only. |
| S12 | 24 in-range states, 19 rate settings | The same predictions are paired with each numerical solution. The network inputs contain no rate constants. |
| S13 | Signed predictions and reference values from S11 and S12 | Each marker compares the two models on the same states and times. |

The scripts use the supplied numerical references and sustained 1% total-QSSA boundaries. S12 uses each state's latest boundary across all rate settings. For each species, average squared errors over time within each state and rate setting, average those MSEs equally, then take the square root. This includes negative predictions and points outside the log–log plotting range. The student has lower RMSE in 12 of the 48 nonzero initial-condition comparisons.

The output contains two parity tables with display counts, 144 paired error values and a plot of S13. Checkpoint mode also writes signed predictions on all 1,001 geometric time nodes. It checks both checkpoint hashes before loading their fitted scalers. The data tables always use the published signed predictions so small hardware-dependent inference differences cannot change a display count.
