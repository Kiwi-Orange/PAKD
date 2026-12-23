# Supplementary analyses

Run commands from the repository root after installing [the dependencies](../requirements.txt).

```bash
python Supplementary/reproduce.py --download
python Supplementary/reproduce.py --download --only 03 04
```

The second command reuses the cached ZIP and reruns only the HMM and weighting analyses. For offline use, pass `--data Source_Data` or `--data Source_Data.zip` in place of `--download`. Each check writes its results to `_outputs/` in a folder matching the analysis name.

| Directory | Default check | Optional experiment |
|---|---|---|
| [01](01_Hidden_Distillation/) | S1 trajectory errors, feature scores and phase cutoffs | Read out six frozen students or run paired training |
| [02](02_Accuracy_Benchmarks/) | Table 2 aggregation and S2 error diagnostics | Refit each benchmark or rerun the POLLU solver |
| [03](03_Sampling_and_HMM/) | S8 and S9 sampling, BIC, boundary and duration summaries | Fit HMMs on alternative grids and train students |
| [04](04_Weight_Ablation/) | S10 individual species and time windows | Train four controls on MM and POLLU |
| [05](05_Generalization/) | S11–S13 prediction errors and paired comparisons | Check every prediction against the original models |
| [06](06_Network_Analysis/) | S14–S16 parameter influence, edge stability and database support | Integrate perturbations and refit networks under resampling |
| [07](07_Time_Varying_SIR/) | S17 SIR trajectories and macro-window RMSE | Train three new teacher–student pairs |
| [08](08_Vector_Field/) | Short training test for a separate MM field | Train six models and run the integration study |

Use [the figure driver](../figures.py) for Figs. 2–6 and S1–S7. It renders the original benchmark cases and uses the unpacked figure tables for Fig. 6 and S1. The later checks create diagnostic plots and tables. Their layout can differ from the composite figures in the paper.

A short run tests the computation with a reduced training budget. A full run uses the study settings. To compare numerical results, use the individual guides to identify the scoring window, reference and unit of replication.
