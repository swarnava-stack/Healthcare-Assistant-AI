# Lung screening assistant — modelling kit

Your contribution is **not** "I fed 2000 scans into a model". It is:

1. a classifier probe on frozen pretrained features (Model 1), and
2. a **Trust Layer** that predicts when Model 1 is wrong, wrapped in
   split-conformal so the "we abstained" decision has a **coverage guarantee**
   (Model 2).

The headline result is the **risk–coverage curve**: *how accurate is the system
on the cases it chooses to answer, and how often does it answer?*

Staging is deliberately out of scope — your CT labels are malignant/benign only,
so staging cannot be learned or justified.

---

## 1. Install

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate

pip install -r requirements.txt
```

`torch` is the only heavy dependency, needed by `src/features.py`. Everything
else runs without it.

## 2. Verify the code before touching your data

```bash
python -m src.selftest
```

This builds synthetic scans, runs split → model → trust → figures, and prints
`[PASS]`. If it fails, the bug is in the code, not your dataset. If it passes,
any later failure is a data problem.

## 3. Build the manifest

```bash
python -m src.manifest --root data/ct --modality ct --out manifests/ct.csv --source lidc
python -m src.manifest --root data/cxr --modality cxr --out manifests/cxr.csv --source iqoth
```

Read the warnings it prints:

- `patient_key_source=filename_guess` — the split may be wrong. Check a sample
  by hand.
- `[fatal] only one class found` — labels are unrecoverable from the folder
  names. Fix with `--labels`.

If your labels are in a spreadsheet:

```bash
python -m src.manifest --root data/ct --modality ct --labels data/ct_labels.csv --out manifests/ct.csv
# CSV columns: path,label  (and optionally patient_id)
```

## 4. Split by patient

```bash
python -m src.splits --manifest manifests/ct.csv --out manifests/ct_split.csv
```

The split is on `patient_key`, never on file. **Skipping this is the single
biggest way to fake a good result** — two slices from one patient in train and
test inflates AUC to nonsense.

## 5. Extract features

```bash
python -m src.features --manifest manifests/ct_split.csv --root . --out cache/ct
```

Slowest step, roughly 5–15 minutes for 2000 images on CPU. Cached, so run once.
CT volumes are collapsed to single axial slices — say this in the writeup.

## 6. Train, trust, report

```bash
python -m src.model  --cache cache/ct --out runs/ct_head
python -m src.trust  --cache cache/ct --model runs/ct_head --out runs/ct_trust
python -m src.figures --cache cache/ct --model runs/ct_head --trust runs/ct_trust --out reports/ct
```

Outputs in `reports/ct/`:

| file | what it shows |
|---|---|
| `risk_coverage.png` | **your headline figure** |
| `calibration.png` | are the probabilities honest? |
| `confusion.png` | error structure at threshold 0.5 |
| `summary.md` | numbers already in prose |

## 7. What to claim, and what not to

Safe to claim:
- "A selective classifier: at 80% coverage, accuracy rose from X to Y."
- "Trust layer + conformal abstention with a stated coverage guarantee."
- "Patient-level splits prevent leakage, verified by `src.splits`."

Unsafe — these will be challenged:
- "Detects lung cancer." It estimates risk on a held-out cohort.
- "Stage prediction." You have no stage labels.
- "Fine-tuned CNN." It's a probe on frozen features; say so.
- "Accuracy 99%." If you see that, you have leakage. Re-run step 4.

## 8. Results are only as good as the labels

Before writing anything up, run the fingerprint check: train the classifier on
`source` (dataset name) instead of `label`. If it scores high, your model can
cheat by recognising the dataset, and your cancer result means less than it
appears to.

## Layout

```
src/
  manifest.py   # scans -> manifest.csv (labels, patient keys, hashing)
  splits.py     # patient-level train/val/test + leakage report
  features.py   # DICOM/PNG -> frozen embeddings + quality signals
  model.py      # Model 1: logistic probe, AUC / Brier / sens@90spec
  trust.py      # Model 2: trust model + conformal abstention
  figures.py    # risk-coverage, calibration, confusion, summary.md
  selftest.py   # end-to-end check on synthetic data
```
