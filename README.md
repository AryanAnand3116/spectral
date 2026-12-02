# Rapid AMR prediction from MALDI-TOF spectra: baselines

This project predicts whether a bacterial isolate is resistant to an antibiotic
from the MALDI-TOF mass spectrum that the lab already records to identify the
species. That answer arrives about a day before conventional susceptibility
testing (AST) finishes.

It gives you a reproducible pipeline on the public **DRIAMS** dataset
(Weis et al., *Nature Medicine* 2022):

| Step | What is implemented |
|---|---|
| Data | DRIAMS loader for the `binned_6000` spectra and `id` label files, with caching. Intermediate (`I`) counts as resistant; ambiguous records are dropped. |
| Your own spectra | The DRIAMS preprocessing for raw spectra: sqrt, Savitzky–Golay, SNIP baseline, TIC normalisation, 3 Da bins. |
| Splits | Grouped by patient (`case_no`), so one patient's isolates never straddle train and test. Also a **temporal** split: train on earlier years, test on the last. |
| Models | Logistic regression, LightGBM (the strongest model in the DRIAMS paper), and a 1D CNN trained with m/z-shift augmentation. |
| Domain shift | Train on one site, test on others (`--external-sites`). A simple local-fine-tuning simulation (`--target-frac`). |
| Uncertainty | Platt or isotonic calibration; ECE, Brier score, reliability diagrams. |
| Abstention | Three-way calls (S / R / abstain) whose thresholds are set to meet clinical **VME** and **ME** targets. Reports coverage and accuracy-vs-coverage curves. |

## Quick start (no download needed)

```bash
pip install -r requirements.txt
```

```bash
python scripts/make_synthetic.py
```

```bash
python scripts/run_baselines.py --root data/synthetic --site DRIAMS-A --split temporal --external-sites DRIAMS-B DRIAMS-C
```

```bash
python -m pytest tests -q
```

The synthetic data (`maldi_amr/synthetic.py`) only exists to exercise the
code. Its numbers mean nothing biologically. It does reproduce the structure
that makes the real problem hard: clone-driven resistance, patients with
several isolates, and site-specific m/z drift and clone mix.

**GPU:** the installed PyTorch is the CPU-only build, so the CNN takes a few
minutes per task. For your RTX 3050, install the CUDA build using the command
from <https://pytorch.org/get-started/locally/>. `--device auto` will then
use it.

## Getting DRIAMS

DRIAMS is hosted on Dryad (doi:10.5061/dryad.bzkh1899q), CC0. It has four
archives, one per Swiss hospital site:

| Archive | Size | Notes |
|---|---|---|
| DRIAMS_B.tar.gz | 3.7 GB | **Start here**: one year (2018), small enough to iterate on |
| DRIAMS_C.tar.gz | 12.4 GB | external test site |
| DRIAMS_D.tar.gz | 42.6 GB | external test site |
| DRIAMS_A.tar.gz | 86.2 GB | main site, 2015–2018: needed for the temporal split |

Run these in Git Bash from the project folder:

```bash
mkdir -p data/driams
```

```bash
curl -L -o data/driams/DRIAMS_B.tar.gz https://datadryad.org/api/v2/files/4244501/download
```

```bash
tar -xzf data/driams/DRIAMS_B.tar.gz -C data/driams
```

As of September 2026 Dryad's API rejects these downloads without a login
token (`401 Unauthorized, must have current bearer token`). If you get that
error, download the file from the dataset page in a browser instead:
<https://datadryad.org/stash/dataset/doi:10.5061/dryad.bzkh1899q>.

The DRIAMS-A archive is larger than your free disk space. The pipeline only
needs the `id/` and `binned_6000/` folders, so stream the archive and extract
just those. This still downloads 86 GB but stores far less:

```bash
curl -L https://datadryad.org/api/v2/files/4244502/download | tar -xzf - -C data/driams --wildcards '*/id/*' '*/binned_6000/*'
```

After extracting you should have `data/driams/DRIAMS-B/id/2018/2018_clean.csv`
and `data/driams/DRIAMS-B/binned_6000/2018/*.txt`. If the extracted folder
has a different name, pass that name to `--site`.

## Running on DRIAMS

See which species/antibiotic pairs have enough labels:

```bash
python scripts/inspect_data.py --root data/driams --site DRIAMS-B
```

Baselines on one site, patient-grouped random split, three seeds:

```bash
python scripts/run_baselines.py --root data/driams --site DRIAMS-B --seeds 0 1 2
```

Deployment-like setting: train on DRIAMS-A 2015–2017, test on A 2018 and on
other hospitals:

```bash
python scripts/run_baselines.py --root data/driams --site DRIAMS-A --split temporal --external-sites DRIAMS-B DRIAMS-C
```

Simulate fine-tuning with 10% of each external site's patients moved into
training and validation:

```bash
python scripts/run_baselines.py --root data/driams --site DRIAMS-A --split temporal --external-sites DRIAMS-B --target-frac 0.1
```

By default the run covers the three tasks the DRIAMS paper highlights:
*E. coli*/ceftriaxone, *K. pneumoniae*/ceftriaxone and *S. aureus*/oxacillin
(MRSA). Choose others with `--tasks "Species:Antibiotic" ...`. Run
`python scripts/run_baselines.py -h` for all options.

The first load of a site parses thousands of text files and caches them to
`cache/`. Later runs start in seconds.

### Outputs (`results/<site>_<split>_<timestamp>/`)

- `metrics.csv`: one row per task × model × seed × evaluation set
- `summary.csv`: mean and std over seeds
- `predictions.csv.gz`: every calibrated prediction, for your own analysis
- `plots/*.png`: ROC, reliability diagram, and accuracy-vs-coverage per task and evaluation set
- `config.json`: the exact arguments used

### Metrics

| Metric | Meaning |
|---|---|
| AUROC (+95% bootstrap CI), AUPRC | Ranking quality. AUPRC matters when resistance is rare. |
| ECE, Brier | Calibration: does "70% resistant" mean 70%? |
| **VME** | Very major error: resistant isolates called S, divided by all resistant isolates. The dangerous error (the patient gets an ineffective drug). The usual AST acceptance target is ≤1.5%. |
| **ME** | Major error: susceptible isolates called R, divided by all susceptible isolates. It causes unnecessary broad-spectrum use. Target ≤3%. |
| coverage | Share of isolates the model makes a call on instead of abstaining ("wait for the AST"). |

The thresholds `t_S` and `t_R` are set on the validation set to satisfy
`--vme-target` and `--me-target`. The test columns show whether they still
hold on new data. Under site shift they usually don't, which is the
motivation for domain adaptation.

## Pitfalls to keep in mind (and to discuss in your report)

1. **Clonal confounding.** MALDI-TOF mostly sees abundant ribosomal proteins
   between 2 and 20 kDa. Most resistance mechanisms are invisible to it:
   β-lactamase enzymes are usually out of range or low abundance, and
   fluoroquinolone resistance comes from point mutations. MRSA's PSM-mec peak
   is a rare exception. Much of the predictive signal comes from the model
   recognising *which clone* an isolate belongs to. That works while the local
   clone mix stays stable and breaks when it changes, for example in a South
   Asian hospital with different circulating clones. The synthetic
   Ciprofloxacin task has no resistance peak at all, only clonal signal, and
   still reaches AUROC > 0.5.
2. **Small validation sets make abstention thresholds noisy.** With a 1.5%
   VME target you need at least 67 resistant validation isolates to tolerate
   a single miss. The script prints a note when you have fewer.
3. **The validation set does double duty.** It is used both for early
   stopping/model selection and for calibration, which is slightly
   optimistic. With enough data, split off a separate calibration set.
4. **DRIAMS is one country and one instrument vendor.** All four sites are
   Swiss and use Bruker instruments. Cross-site results within DRIAMS
   understate the shift you would see at a hospital in another country.
5. **Patient leakage.** Always keep the `case_no` grouping. A random
   spectrum-level split inflates AUROC because it scores the model on repeat
   isolates from patients it trained on.

## Suggested experiments for the project

1. **Reproduce** the DRIAMS-paper LightGBM results on DRIAMS-A with the
   temporal split. The paper reports AUROCs of roughly 0.74–0.80 for the
   three default tasks; check its figures for the exact values.
2. **Transfer curve:** train on A, test on B, C and D, with `--target-frac`
   set to 0, 0.05, 0.1 and 0.25. How much local data recovers performance?
3. **Domain adaptation** (next step to implement): CORAL or DANN-style
   feature alignment in `cnn.py`, compared against the pooled-data
   fine-tuning above.
4. **Better abstention:** replace the plug-in thresholds with conformal risk
   control, which gives finite-sample guarantees on VME.
5. **Probe confounding:** do the model's important bins match known
   resistance markers, or species/clone peaks?

## Web app

A local app for microbiologists, with two views:

- **Isolates:** a worklist of held-out isolates, drawn from the 20% of
  patients the models never trained on. Each isolate shows its spectrum and a
  predicted antibiogram of S, R or wait-for-AST calls next to the lab's real
  AST result. Selecting an antibiotic marks the peaks that drove that call on
  the spectrum. You can also load your own spectrum file.
- **Validation:** every run in `results/`. It shows a model comparison, ROC
  and calibration plots, and a threshold explorer: drag the S and R
  thresholds to see coverage, VME and ME change on the test set.

To start it, train the demo models once:

```bash
python scripts/train_demo_model.py --root data/driams --site DRIAMS-B
```

Then run the server:

```bash
python scripts/serve.py
```

and open http://localhost:8765. The server only listens on your own machine.

## Using your own hospital's spectra

1. Export the spectra to text (`m/z intensity` per line). For Bruker
   `fid`/`acqu` folders, MALDIquantForeign in R can do this.
2. Bin them:
   `python scripts/preprocess_raw.py --in raw/2025 --out data/local/LOCAL/binned_6000/2025`
3. Write `data/local/LOCAL/id/2025/2025_clean.csv` with columns `code`,
   `species`, `case_no` and one `R`/`I`/`S` column per antibiotic.
4. Copy or symlink `LOCAL/` next to the DRIAMS sites and pass
   `--external-sites LOCAL`.

## Layout

```
maldi_amr/
  driams.py        loading ids + binned spectra, label encoding, per-task arrays
  preprocess.py    raw spectrum -> 6000 bins (DRIAMS pipeline)
  splits.py        patient-grouped random split, temporal split
  models.py        logistic regression, LightGBM, model factory
  cnn.py           1D CNN + drift augmentation
  calibration.py   Platt / isotonic, ECE, reliability
  selective.py     VME/ME-targeted abstention thresholds, risk-coverage
  evaluate.py      metrics for one prediction set
  plots.py         per-task figures
  synthetic.py     fake DRIAMS-shaped data for testing
scripts/
  run_baselines.py main experiment runner
  inspect_data.py  which tasks have enough labels
  preprocess_raw.py
  make_synthetic.py
tests/test_pipeline.py
```

## Reference

Weis C, Cuénod A, Rieck B, et al. *Direct antimicrobial resistance
prediction from clinical MALDI-TOF mass spectra using machine learning.*
Nature Medicine 28, 164–174 (2022).
