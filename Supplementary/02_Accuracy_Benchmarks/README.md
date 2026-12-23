# Benchmark accuracy · Table 2 and Figure S2

Run from the repository root.

```bash
B=Supplementary/02_Accuracy_Benchmarks
python "$B/verify.py" --data Source_Data --out _outputs/accuracy
python "$B/replay_pollu.py" --out _outputs/pollu_replay
```

The first command aggregates per-seed scores for all four systems, checks the sample standard deviations and recomputes Fig. S2a,b from 240,000 concentration rows. The Table 2 MM QSSA calculation is deterministic. The POLLU reduced QSSA trajectory did not meet the full-window validation requirement. Its table cells remain empty.

The second command reruns the POLLU closure and the saved networks for 12 distinct initial conditions. It writes trajectories, a fallback mask and a JSON report. The closure takes the other concentrations from the BDF solution. In the reference run, 104 of 12,000 evaluations used sequential fallback. These points account for more than 99.9% of the squared QSSA error in y6 and y10. For the diagnostic plots and trajectory atlas, use `python figures.py --only S2-S3`.

## Repeat the training

The three paired training seeds are 42, 142 and 242. Each runner writes to its own output directory. Use the short checks first.

| Guide | Evaluation |
|---|---|
| [Michaelis–Menten](mm/) | 24 initial conditions, four species and condition-specific slow windows |
| [POLLU](pollu/) | 20 species, one fixed initial condition and a slow window beginning at 0.0001 s |
| [Fisher–KPP](fisher/) | 100 interior nodes, method-of-lines reference and a slow window beginning at 0.21 |
| [MCF7](mcf7/) | Experimental readouts and treatment conditions |

RMSE uses raw predictions before display clipping. Each case retains its own scale. The individual guides describe the underlying references and averaging rules.
