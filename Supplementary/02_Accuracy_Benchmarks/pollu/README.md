# POLLU accuracy · Table 2

Run from the repository root. Set `DATA` to the extracted `Source_Data` directory.

```bash
P=Supplementary/02_Accuracy_Benchmarks/pollu
python "$P/run.py" --data "$DATA" --out results/table2/pollu
python "$P/run.py" --data "$DATA" --out results/table2/pollu-fit --train
```

The first command checks the reported means and sample SDs against the three seed scores. The POLLU reduced QSSA entries remain unavailable because the full-interval integration was not validated.

The second command checks the numerical reference against Radau and BDF, then trains one Teacher, HMM and Student per seed. The Teacher uses 1,000 observations, up to 2,500 epochs and patience 500 on training loss. The two-state HMM uses 4,999 feature rows. The shared [Student loop](../../04_Weight_Ablation/controls.py) uses 1,000 epochs and a plateau scheduler for Table 2. The weighting comparison in S10 uses a separate cosine schedule.

RMSE pools all 20 species at 4,999 logarithmic midpoints or at the 2,499 midpoints from 0.0001 s onward. Predictions retain their signs. The output includes per-seed models, scaling constants, HMM guidance, predictions and scores.

For a short execution test, add `--seeds 42 --teacher-epochs 3 --student-epochs 1` to the training command. The short run tests data flow only. Fresh runs can vary with numerical libraries.
