# PAKD · Phase-aware knowledge distillation

**Data-Driven Phase-Aware Knowledge Distillation for Stiff Chemical Reaction Networks**<br>
Sheng Ran · Liu Hong · Wuyue Yang

[Quick start](#quick-start) · [Source Data](https://github.com/Kiwi-Orange/PAKD/releases/tag/source-data-v1) · [Figures](#recreate-the-figures) · [Supplementary experiments](#supplementary-experiments)

A fast binding reaction can end well before a product begins to accumulate. PAKD trains a small neural network to predict the slow evolution directly from the initial conditions and time. A hidden Markov model (HMM) assigns kinetic regimes to a teacher's predictions. The estimated persistence of each regime determines how much its errors contribute to student training.

![PAKD workflow from observations to a trained student. The HMM supplies weights for matching teacher outputs and hidden features.](docs/figures/workflow.png)

## Quick start

The commands below use Python 3.12. They were tested on macOS with CPU execution. The root folder is the working directory unless a benchmark guide specifies otherwise.

```bash
git clone https://github.com/Kiwi-Orange/PAKD.git
cd PAKD
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python MMReaction/predict.py
```

The last command loads the saved student and its scaling maps. It writes 500 time points and four concentrations to `_outputs/mm_student.csv` for the initial condition in Fig. 2d. Inference needs only the student and the scalers. To supply another initial composition within the training range, run `python MMReaction/predict.py --enzyme 800 --substrate 900`. Initial complex and product concentrations are zero. The display curves use a zero floor. Table 2 uses signed predictions.

## What the student retains

![MM concentration trajectories over time for E, S, ES and P. The HMM student omits the early binding response while both students follow the later evolution.](docs/figures/mm_comparison.png)

**Michaelis–Menten kinetics · Supplementary Fig. S10a–d.** The pale region marks the initial binding transient. Both students have the same architecture. Curves show means over three paired seeds for one initial composition. In the shaded interval, the HMM-weighted student retains 1.9–3.0% of the reference net changes in E, S and ES. The log-weighted student retains 98.2–99.5%. Both track the subsequent slow evolution. [Plot source](docs/plot_example.py) · [Weighting controls](Supplementary/04_Weight_Ablation/)

## Check the published results

```bash
python Supplementary/reproduce.py --download
```

This downloads the [49 MB Source Data archive](https://github.com/Kiwi-Orange/PAKD/releases/download/source-data-v1/Source_Data.zip) once to `_outputs/`, checks its SHA-256 digest and verifies all 151 files in the manifest. Eight analyses write fresh tables and plots to separate folders there. Most checks use the published observations, predictions or fitted quantities. The explicit-field pilot runs a small training test. Full training commands are in the individual guides below.

Already have the file? Use `--data path/to/Source_Data.zip` or `--data path/to/Source_Data` in place of `--download`. To check one comparison, append `--only 04`. To inspect the data or render the complete set of benchmark figures, unpack the downloaded ZIP once.

```bash
python -m zipfile -e _outputs/Source_Data.zip .
python figures.py --data Source_Data
```

## Recreate the figures

[`figures.py`](figures.py) runs each benchmark in a separate process. For example, `python figures.py --only 2 4` uses just the saved checkpoints and bundled inputs. For Fig. 6 and Fig. S1, add `--data Source_Data`. Figure 1 is a schematic. All generated figures go to `_outputs/`.

| System | Main figure | Supplementary figures | What to inspect |
|---|---|---|---|
| [Michaelis–Menten](MMReaction/) | [2](MMReaction/make_nature_figure.py) | [S1](Supplementary/01_Hidden_Distillation/) | Four species, QSSA, phase boundaries and feature matching |
| [POLLU](POLLU/) | [3](POLLU/make_nature_figure.py) | [S2–S3](POLLU/make_supplementary_figures.py) | Atmospheric chemistry, closure errors and trajectories of 20 species |
| [Fisher–KPP](Fisher%E2%80%93KPP/) | [4](Fisher%E2%80%93KPP/make_nature_figure.py) | [S4](Fisher%E2%80%93KPP/make_supplementary_3d_figure.py), [S5](Fisher%E2%80%93KPP/make_supplementary_figures.py) | Reaction–diffusion profiles and fitted coefficients |
| [MCF7](HPN-DREAM/) | [5](HPN-DREAM/make_nature_figure.py), [6](HPN-DREAM/make_candidate_networks.py) | [S6–S7](HPN-DREAM/make_supplementary_figures.py) | Treatment responses and candidate networks for 41 antibody readouts |

**Interpreting differences.** Fig. 2e evaluates the physical MM Jacobian along predicted trajectories. It measures a trajectory-based stiffness proxy. Fig. 3e reports hardware-dependent timings. Fig. 4e fits coefficients from the saved student. Source Data identifies the estimates recovered from the original Fig. 3e and 4e graphics separately from the new measurements and fits. The plots generated here use the new calculations. The Fig. 6 network represents fitted associations between readouts. Its display filter excludes overlapping gene targets.

## Supplementary experiments

| Guide | Paper location | Analysis or training task |
|---|---|---|
| [01 · Hidden distillation](Supplementary/01_Hidden_Distillation/) | S1 | Score six saved students or repeat matched training |
| [02 · Benchmark accuracy](Supplementary/02_Accuracy_Benchmarks/) | Table 2, S2 | Compare full and slow windows, replay the POLLU closure |
| [03 · Sampling and HMM](Supplementary/03_Sampling_and_HMM/) | S8–S9 | Vary query density, state count and time grid |
| [04 · Weighting controls](Supplementary/04_Weight_Ablation/) | S10 | Compare HMM, log, uniform and numerical supervision |
| [05 · Generalization](Supplementary/05_Generalization/) | S11–S13 | Test nearby initial conditions and rate mismatch |
| [06 · Network analysis](Supplementary/06_Network_Analysis/) | Fig. 6, S14–S16 | Perturb fitted parameters, compare edge selection and check database support |
| [07 · Time-varying SIR](Supplementary/07_Time_Varying_SIR/) | S17 | Retrain with a prescribed time-dependent transmission rate |
| [08 · Explicit vector field](Supplementary/08_Vector_Field/) | Supplementary pilot | Compare numerical integration, spectra and prediction error |

Use the [supplementary guides](Supplementary/) to reproduce a particular experiment. They fix the relevant sampling rules, seeds, model inputs and training budgets. The original four benchmark folders contain the models, checkpoints and case-specific training routines. Training from scratch can give different values across devices and numerical libraries. Load PyTorch checkpoints only from trusted sources.

For the original MM training routines, run `python MMReaction/prepare_data.py` to expand the compressed observations and teacher queries into their original NumPy files. The supplementary runners can read the compressed data directly.

### Data and attribution

`Source_Data/Figure_index.csv` maps the six main and seventeen supplementary figures to their tables. The archive includes the data cited as Supplementary Data S1. Each figure folder documents units, processing and the origin of the values. Read `None` as a literal treatment label in MCF7 tables.

The experimental case uses the [HPN-DREAM Breast Cancer Network Inference Challenge, Synapse syn1720047](https://www.synapse.org/#!Synapse:syn1720047) (Hill et al., *Nature Methods* **13**, 310–318, 2016). Consult the original provider for access and reuse terms. See `Source_Data/Tables/MCF7/README.md` for pathway database attribution and matching rules.
