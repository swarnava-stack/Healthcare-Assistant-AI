# Three-day plan

Assumes ~10 focus hours/day and a modest dataset. Cut scope, not rigour.

---

## Day 1 — data and one honest baseline

**Goal:** a real AUC on a real test split, and the figures.

- [ ] `pip install -r requirements.txt`
- [ ] `python -m src.selftest` → must print `[PASS]`
- [ ] `src.manifest` on the **CT** set. Read the warnings.
- [ ] `src.splits` → confirm `patients in more than one split: 0`
- [ ] `src.features` (~10 min)
- [ ] `src.model` → write down test AUC. Whatever it is, it's your baseline.
- [ ] `src.trust` + `src.figures` → look at `risk_coverage.png`

If test AUC is < 0.6: check the class balance first, then dedupe by patient.
Don't touch the model yet — a data bug looks identical to a weak model.

**Deliverable:** four figures and a number you can defend.

## Day 2 — the CXR half, and the honest comparison

**Goal:** the same pipeline on chest X-rays so the project spans both modalities.

- [ ] Repeat manifest → splits → features → model → trust → figures for `cxr`
- [ ] Compare: CXR AUC vs CT AUC. This difference *is* your argument for a CT
      referral cascade — CXR is cheap and less accurate, CT is scarce.
- [ ] Write `results.md` using the auto-generated `summary.md` from both runs
- [ ] State the limitation in the same paragraph: separate patient cohorts, so
      this is a comparison of two cohorts, not one cascade measured end-to-end.

**Deliverable:** a side-by-side table plus the caveat.

## Day 3 — the app, minimal and working

**Goal:** something a teacher can click, that doesn't lie.

- [ ] Supabase: create project, run the two tables from the schema below,
      enable RLS, seed one admin
- [ ] Flask: app factory, `POST /api/scan` (auth required), load `model.joblib`
      and `trust.joblib`, return `{probability, trust, decision}`
- [ ] Upload page: one file input, one result card showing
      **risk %, trust %, and report / abstain**
- [ ] Chat: Gemini with a **rules check first** (breathlessness, chest pain)
      and the no-drug instruction
- [ ] Admin page: table of scans with model version and decision, no raw chat text

Decision rule to display:

```
trust >= q  → show probability, label it "estimated risk, not a diagnosis"
trust <  q  → show "Inconclusive — radiologist review recommended"
              and do NOT show a percentage
```

That single branch is the most defensible thing in the whole project. Do not
skip it to make the demo look better.

---

## What to drop

- React. Jinja templates ship in an hour.
- RAG over guidelines. Only add if a figure is already finished.
- Staging, stage heuristics, "Stage II" style output.
- 3D fine-tuning. Not in three days on CPU.
- Fine-tuning at all. Frozen features + a probe is honest and fast.

## The three questions you will be asked

1. **"Is this yours?"** — The trust layer and the conformal abstention policy.
   Show `src/trust.py`; it's short and every feature is explainable.
2. **"How do you know it works?"** — Patient-level splits, a test set touched
   once, and the risk–coverage curve.
3. **"What are the limits?"** — Binary labels so no staging; separate cohorts;
   frozen features so not a trained-from-scratch network; small n. Say all four
   before they ask.
