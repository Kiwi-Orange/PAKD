# HPN-DREAM · MCF7

The paper uses the MCF7 subset of the [HPN-DREAM Breast Cancer Network Inference Challenge](https://www.synapse.org/#!Synapse:syn1720047). Readouts correspond to antibodies. Some antibodies recognize overlapping gene targets. See [the benchmark training guide](../Supplementary/02_Accuracy_Benchmarks/mcf7/) and [network analysis](../Supplementary/06_Network_Analysis/) for the data roles, noise model and sensitivity checks.

From the repository root, run `python figures.py --only 5 S6-S7` for the trajectories and `python figures.py --only 6 --data Source_Data` for the fitted networks. The heatmaps use 445 Teacher and 256 Student edges. The graphs display 435 and 249 edges after excluding overlapping target sets. The visualization filter preserves the fitted Hill terms.

The full cohort of 36 treatment combinations contributes 96 positive query times per condition to the phase plot. The original archive also stores time-zero padding. The plotting script removes those 36 rows before estimating the displayed switch time.
