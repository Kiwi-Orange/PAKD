# MCF7 candidate networks

Run these commands from this directory after installing the repository dependencies. The analysis has three entry points with different computational costs.

## Check the published statistics

```bash
python verify.py --data /path/to/Source_Data --out results/check
```

Point `--data` to the unpacked folder containing `Fig_6`, `Fig_S14`, `Fig_S15`, `Fig_S16` and `Tables/MCF7`. This offline check requires NumPy, pandas and Matplotlib. It writes a diagnostic plot and CSVs for the following analyses.

| Source | Calculation |
| --- | --- |
| Fig. 6 and database table | Threshold the original gate matrices at 0.5, remove self-pairs and identify shared gene annotations. Match exact gene symbols in both directions against deduplicated archived OmniPath records. |
| Fig. S14a,b | Recalculate the maximum response for each of 256 Student edges from 3,072 single-coordinate perturbations. |
| Fig. S14c–h | Divide each stored target-derivative MSE by the refitted MSE at factor one within the same probe and coordinate. The 18 scans retain all 168 requests. This check uses the stored nuisance fits. |
| Fig. S15 | Recompute network sizes, frequencies, all 1,225 unordered fit-pair Jaccard values per model and Nogueira stability from binary selections. |
| Fig. S16 | Retain edges selected in at least 40 of 50 fits and exclude readout pairs with overlapping annotated gene sets. The cores have 49 Teacher edges and 56 Student edges, including 23 shared edges. |

The original networks contain 445 Teacher and 256 Student edges with 141 shared edges. The display filter leaves 435 and 249 cross-target pairs. Of these, 53 and 37 have a same-direction match. Each ordered readout pair contributes once per matching category. The SIGNOR subset requires an exact source token. Phosphorylation matches require the substrate's original amino acid and residue number. The check uses matched records distributed with the archive and cannot discover omissions from the full database snapshots. See `Tables/MCF7` for provenance and attribution.

For the stability analysis, all 1,640 ordered pairs of distinct readouts enter the calculations. Jaccard overlap divides the intersection size by the union size for each pair of fits. Nogueira stability uses one minus the mean unbiased edge-selection variance divided by `q(1-q)`, where `q` is the mean density. The pairwise overlaps share fits. Repeated selection under the working noise model does not establish biological reproducibility or causal direction.

## Integrate all sensitivity perturbations

```bash
python perturb.py --workers 3 --out results/egf
python verify.py --data /path/to/Source_Data --out results/reintegrated \
    --perturbations results/egf/perturbations.csv
```

For a small test, pass `--limit 12` to integrate one edge. Partial results have a separate filename. This step requires SciPy and the two small CSVs in [conditional_egf](conditional_egf). They supply the conditional EGF fit on the original 256-edge Student support. The fitted parameters differ from those of the unrestricted original network.

- `edges.csv` stores the Hill constant, exponent, effective amplitude (shared gate times EGF coefficient) and the activation fraction in the Hill mixture, indexed by source and target.
- `nodes.csv` stores the fitted surrogate's normalized initial state, decay, basal term and conversion from normalized displacement to units of the working noise SD. The conversion equals the surrogate range divided by the pooled residual SD for that readout.

LSODA integrates all 41 states over 0–240 minutes at relative and absolute tolerances of 1e-9 and 1e-11. Each coordinate changes by ±10% and ±20%, with exponents clipped to [0.1, 6]. The score is the RMS displacement across all readouts at 5, 15, 30, 60, 120 and 240 minutes. A total of 187 edges exceed 0.1 working-noise SD in at least one perturbation. This is a predictive sensitivity measure. Parameters may remain nonunique.

## Refit the paired networks

The [MCF7 training module](../02_Accuracy_Benchmarks/mcf7/) and [Hill estimator](../../HPN-DREAM/darts_hill_discovery.py) are required. The default input is `HPN-DREAM/experimental/MIDAS/MD_MCF7_main.csv` from the repository root. Use `--midas PATH` for a copy. Each fit requires a fresh output subdirectory.

```bash
python refit.py --fit 1 --quick --out results/refits
```

The CPU smoke test trains both networks and runs both Hill stages for one epoch each. The study ran derivative matching on Apple MPS and trajectory matching on CPU. To repeat that protocol on compatible hardware, run the following commands from a shell.

```bash
for i in $(seq 1 50); do
    python refit.py --fit "$i" --device mps --out results/refits || break
done
python refit.py --aggregate --out results/refits
```

The default `--device cpu` runs both stages on CPU. Hardware and library versions can affect which edges pass the gate threshold. A full run trains 50 paired neural models and fits 100 Hill networks. The archive check above avoids that cost.

The resampling script groups 312 observations by their 194 distinct treatment and time combinations. It estimates a pooled covariance from the within-group residuals with 118 degrees of freedom. For fit IDs 1–50 it samples a Gaussian vector around each group mean with seeds 810001–810050 and keeps signed labels. Both models use the same draw. The optimizer seed stays at 42. Each model supplies 36 clipped trajectories on 97 times. Per-condition min–max scaling precedes the Hill fit.

The additive Hill model shares gates across treatments and fits condition-specific coefficients. The two phases allow 3,000 and 500 epochs with early stopping. The wrapper reuses the original joint optimizer, including repeated shared parameters in its parameter list. PyTorch 2.5.1 and torchode 1.0.1 support this implementation. The second phase starts with the restored first-phase weights and a fresh optimizer. The output includes the neural checkpoints, training losses, dense predictions, Hill parameters and gate matrices. Aggregation requires all 50 paired fits and writes fresh binary selections and summary statistics.
