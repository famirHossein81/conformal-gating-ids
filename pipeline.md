# The pipeline: from this draft to a paper that deserves a Q1 journal

Sit down for a moment before you open Kaggle.

You did a lot of work, and some of it is good. The question you asked ("is it the cascade, or is it the class weighting?") is a good question. The problem is not your effort. The problem is that the experiments were run in a way that lets a reviewer say "I don't believe these numbers", and once a reviewer says that, nothing else in the paper matters.

So we are going to do it again, properly, once. I will tell you exactly what to do, in order, and why. When something says **MUST**, it is not a suggestion. When I give you a number (a seed, a threshold, a list of columns), use that number; do not "improve" it after seeing results. If something in here turns out to be impossible (a column is missing, a file has a different size), **stop and tell me**. Don't guess. Guessing is how the last version went wrong.

Read the whole document once before you start. Then work through it step by step.

---

## Part 0. Five rules you never break

1. **The test data is sacred.** You never choose anything (a hyperparameter, α, β, the power s, a threshold, which seed to report, which model to show) by looking at test results. Every choice is made on the *development set* or the *calibration set*, as written below. *Why:* the moment you tune on test, your numbers measure how well you tuned, not how well the method works. Reviewers can smell it (your old code literally says α = 0.008 was chosen so test coverage ≥ 99%).
2. **Write the plan down before you run, and don't change it after.** You will freeze `analysis_plan.md` (Step 1) and commit it with a date. If you must change something later, you write the change and the reason in a "Deviations" section. *Why:* this is what turns "we tried things until it worked" into science.
3. **Every number in the paper comes from a file.** No number is typed by hand from a console log. A script reads the result files and produces every table and figure. *Why:* last time the same quantity appears as 950 and 954, and a CI was simply wrong. That can't happen if tables are generated.
4. **One shared code module.** Weighting, gating, metrics, splitting are written **once** in `src/` and imported everywhere. *Why:* your current scripts implement the conformal gate three different ways.
5. **Report what happens, not what you hoped.** If the proposed thing loses, the table says so. A Scientific Reports paper can be accepted with "method X is not better than Y, and here is exactly why", but never with a hidden loss.

---

## Part 1. What the new paper will be about

Forget "we propose a framework". The new paper is a **careful empirical study** with one practical tool. Its story:

> In imbalanced IoT intrusion detection, is rare-attack detection driven by the **classifier topology** (flat vs. 2-tier vs. 3-tier cascade), by the **class weighting**, by the **learner**, or by the **decision rule**? And can a **conformal false-alarm gate** give an *auditable* false-alarm budget, when does that guarantee break (drift), and how much benign traffic is needed to repair it?

Research questions (these go into `analysis_plan.md` word for word):

- **RQ1 (weighting).** Does class weighting (balanced / class-balanced / power-scaled class-balanced) improve rare-attack detection over no weighting, for a flat model?
- **RQ2 (topology).** With weighting held fixed, do 2-tier and 3-tier cascades differ from a flat model in rare-attack detection?
- **RQ3 (learner).** Do LightGBM, XGBoost, Random Forest and an MLP differ at the same false-alarm budget?
- **RQ4 (decision rule).** At the same nominal false-alarm level α, does the conformal gate differ from the plain percentile threshold, and does the high-probability (PAC) gate behave as theory predicts?
- **RQ5 (validity and drift).** Is the realised false-alarm rate ≤ α when calibration and test are exchangeable, how badly is it violated under the UNSW-NB15 official-split drift, and how many labelled benign flows from the new environment are needed to restore it?
- **RQ6 (cost).** What does inference cost on a CPU, measured on the real models?

Pre-registered hypotheses and decision criteria (also go into `analysis_plan.md`):

| ID | Hypothesis | How it is decided |
|---|---|---|
| H1 | Every weighting scheme gives higher **rare macro-F1** than no weighting (flat LightGBM, primary operating point). | Corrected t-test, Holm-adjusted p < 0.05, per dataset. |
| H2 | 2-tier and 3-tier cascades are **equivalent** to flat in rare macro-F1 when all use the CB weighting. | "Equivalent" only if the 95% corrected CI of the difference lies fully inside [−0.02, +0.02]. Otherwise "different" (if p_Holm < 0.05) or "inconclusive". |
| H3 | Under exchangeable splits, conformal gate pooled realised FPR is consistent with ≤ α at every feasible α. | The Clopper–Pearson 95% lower bound of pooled FPR must be ≤ α. |
| H4 | Conformal and percentile gates are equivalent in rare macro-F1 at the same α. | Equivalence margin ±0.01, as in H2. |
| H5 | (exploratory) Learners differ at the primary operating point. | Corrected t-test, Holm. No direction assumed. |

**Primary operating point** (pre-registered, used for every headline number): *conformal gate, α = 0.01, attack-type assignment A0 (plain argmax).* Everything else is secondary.

**Primary metrics:** rare macro-F1 and benign FPR. Secondary: rare macro-recall, rare macro-precision, macro-F1 over all classes, attack detection rate, MCC.

---

## Part 2. Step-by-step

### Step 1. Freeze the plan (half a day, before any experiment)

1. Create a GitHub repository (private for now is fine). Name it e.g. `iot-nids-weighting-conformal`.
2. Create `analysis_plan.md` and paste in, unchanged: Part 0 rule 1, Part 1 (RQs, hypotheses table, primary operating point, primary metrics), and the dataset, split, model, decision-rule, metric and statistics definitions from Steps 3 to 10 below.
3. Commit it. The commit date is your proof that the plan came before the results. (If you want to be extra solid, also upload it to OSF, <https://osf.io>, as a registration. Optional.)
4. Add a section at the bottom called `## Deviations` and leave it empty. Every later change goes there with date and reason.

### Step 2. Set up the code base

Repository layout. Create exactly this:

```
iot-nids-weighting-conformal/
  analysis_plan.md
  README.md
  src/
    common.py          # splits, groups, weights, gates, assignment, metrics, stats (Step 4-10)
    data_botiot.py     # Step 3.1
    data_unsw.py       # Step 3.2
    data_ciciot.py     # Step 3.3
    data_edge.py       # Step 3.4
    models.py          # builders for LGBM, XGB, RF, MLP, SMOTE-LGBM, BRF, cascades (Step 6)
    run_experiment.py  # the main loop for one (dataset, learner) (Step 12)
    validity_drift.py  # Step 9
    profile_cost.py    # Step 11
    aggregate.py       # reads results/ and writes ALL tables and figures (Step 13)
  notebooks/           # thin Kaggle notebooks that only call src/ (Step 12)
  results/             # downloaded Kaggle outputs (not committed if large)
  paper/
```

Rules for the code:

- **Delete** from the released code: the comments "Professor Vance", "Q1 Improvement Plan", "deep referee", "ITERATION n", "FULL EMPIRICAL DOMINANCE AUDIT". **Delete** all hard-coded paths like `D:/Zorba/...`. Paths come from one argument `--data_dir` and one `--out_dir`.
- **Delete** these old scripts entirely; they are replaced: `run_rf_xgb_baselines.py`, `test_official_unsw_split.py`, `compute_unsw_drift.py`, `run_deep_referee_experiments.py`, `download_bot_iot.py`, `generate_clean_figure1.py`. Keep `test_conformal_validity.py` only as a unit test (Step 9.4).
- Every function that does something random takes a `seed` argument. No global `np.random.seed`.
- Determinism settings:
  - LightGBM: `seed=<seed>, deterministic=True, force_col_wise=True, num_threads=4, verbose=-1`
  - XGBoost: `random_state=<seed>, n_jobs=4, tree_method="hist"`
  - Random Forest: `random_state=<seed>, n_jobs=4`
  - PyTorch: `torch.manual_seed(seed); np.random.seed(seed); torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False`
- **Model seed** for run `r` is always `10_000 + r`.
- Cast all feature matrices to `float32` (memory).

How to get `src/` into Kaggle:

1. Zip the `src/` folder. On Kaggle: *Datasets → New Dataset → upload* → name it `nids-src`. Each time the code changes: open the dataset → *New Version* → upload the new zip.
2. In every notebook, first cell:
   ```python
   import sys, subprocess, json, platform
   sys.path.insert(0, "/kaggle/input/nids-src/src")
   open("/kaggle/working/env.txt","w").write(
       subprocess.run(["pip","freeze"],capture_output=True,text=True).stdout
       + "\n\n" + subprocess.run(["lscpu"],capture_output=True,text=True).stdout
       + "\n\n" + platform.platform())
   ```
3. Put a file `src/VERSION` containing the git commit hash. Every result file you write includes this hash in a column `code_version`. *Why:* months from now you must know which code made which number.
4. In each notebook's settings: *Environment → Pin to original environment.* *Why:* Kaggle updates its Docker image; pinning makes re-runs use the same library versions.

### Step 3. Datasets

You will use **four** datasets. TON-IoT Modbus is **dropped** from the main paper (4 register features, 71.5% duplicates, conflicting labels; it cannot answer our questions). You may mention it in one sentence in the Discussion as excluded and why.

General rules for every dataset (implement them in each `data_*.py`):

1. **Assert, don't assume.** After loading, assert the expected columns exist and (where given) the expected row counts. If an assert fails, stop and tell me.
2. **Label strings:** strip whitespace. Do not lower-case unless I say so.
3. **Infinity:** replace `±inf` by `NaN`.
4. **Benign class name** is normalised to `"Benign"` in every dataset.
5. **Families** (for the 3-tier cascade) are given below. Write the mapping as an explicit dictionary; assert every label is mapped.
6. **Sampling rule (where I say so):** count each class in the *full* raw data first (pass 1, read only the label column). Then in pass 2, keep **every** row of a class whose full count is `< T`, and keep each row of a larger class independently with probability `f`, using `rng = np.random.default_rng(2026)` and processing files in sorted order. Write the before/after counts into `dataset_report.json`.
7. **Rare set:** after sampling, compute the share of each *attack* class in the whole pool. **Rare = attack class with share < 2%.** This set is fixed once, saved in `dataset_report.json`, and never changed. (For UNSW-official the share is computed on the official training partition.)
8. **Groups (duplicate control):** after preprocessing, every row gets a group id equal to the hash of its feature vector (code in Step 4). Rows with identical features share a group and are never split across train / calibration / test.
9. Write `dataset_report.json` with: source (Kaggle slug and version number), raw counts per class, sampled counts per class, the rare set, the family map, features used, features dropped and why, % of rows that are exact duplicates, number of groups whose rows have more than one label (label conflicts) and how many rows they contain.

#### 3.1 Bot-IoT (5% extract)

- **Source:** the Kaggle dataset you used (`vigneshvenkateswaran/bot-iot-5-data`). Record its version number. Load only files matching `reduced_data_*.csv`. **Remove** the fallback that loads "any CSV under /kaggle/input"; if no file matches, raise an error.
- Normalise column names: `c.strip().lower()`.
- **Label = composite:** if `category == "Normal"` → `"Benign"`; otherwise `category + "-" + subcategory`. Expected labels: `Benign, DDoS-HTTP, DDoS-TCP, DDoS-UDP, DoS-HTTP, DoS-TCP, DoS-UDP, Reconnaissance-OS_Fingerprint, Reconnaissance-Service_Scan, Theft-Keylogging, Theft-Data_Exfiltration`. Assert that these 11 and only these appear. If not, stop and tell me.
- **Sampling:** `T = 100_000`, `f = 0.04`.
- **Features, main configuration (18):**
  - categorical: `proto, flgs, state`
  - numeric: `pkts, bytes, dur, mean, stddev, sum, min, max, spkts, dpkts, sbytes, dbytes, rate, srate, drate`
- **Dropped, with reason** (write these reasons in the paper's Methods):
  - identifiers / time: `pkseqid, stime, ltime, saddr, daddr, sport, dport, seq`
  - duplicated encodings: `flgs_number, proto_number, state_number`
  - capture-wide per-IP aggregates (identity and future leakage): `tnbpsrcip, tnbpdstip, tnp_psrcip, tnp_pdstip, tnp_perproto, tnp_per_dport, ar_p_proto_p_srcip, ar_p_proto_p_dstip, n_in_conn_p_dstip, n_in_conn_p_srcip, ar_p_proto_p_sport, ar_p_proto_p_dport, pkts_p_state_p_protocol_p_destip, pkts_p_state_p_protocol_p_srcip`
  - targets: `attack, category, subcategory`
- **Sensitivity configuration "BotIoT+agg":** the same plus the 14 aggregates. Run it only for flat LightGBM with all 4 weightings (Step 6), all 10 runs. *Why:* it shows the reader how much the aggregates inflate results.
- **Families:** `Benign | DoS: DoS-* | DDoS: DDoS-* | Reconnaissance: Reconnaissance-* | Theft: Theft-*`.
- Expected rare set (verify, don't force): DoS-HTTP, DDoS-HTTP, Theft-Keylogging, Theft-Data_Exfiltration. Reconnaissance classes will **not** be rare. Good, that is the point.
- **Important limitation to state in the paper:** Bot-IoT has only 477 benign flows, so FPR on Bot-IoT can only be measured in steps of about 1%. Bot-IoT is used for RQ1 to RQ3, **not** to test the gate's validity (RQ5).

#### 3.2 UNSW-NB15

- **Source:** use the original CSVs, not parquet: `UNSW_NB15_training-set.csv` and `UNSW_NB15_testing-set.csv` (Kaggle dataset `mrwellsdavid/unsw-nb15` has them; record slug and version).
- **Assert:** training-set has **175,341** rows and testing-set has **82,332** rows. *Why:* your old scripts disagree about which file is which (review item C9). This assert ends that.
- Label = `attack_cat` stripped; `"Normal"` → `"Benign"`. Expected 10 labels: `Benign, Analysis, Backdoor, DoS, Exploits, Fuzzers, Generic, Reconnaissance, Shellcode, Worms`.
- **Features (42):** all columns except `id, label, attack_cat`. Categorical: `proto, service, state`.
- **Sensitivity configuration "UNSW-noTTL":** drop `sttl, dttl, ct_state_ttl` (known testbed artefacts). Flat LightGBM, 4 weightings, UNSW-random protocol only.
- No sampling.
- **Two protocols** (both required):
  - **UNSW-official:** train/calibrate on the training-set file, test on the testing-set file (drift setting; Step 4.3).
  - **UNSW-random:** pool both files and use the standard 2×5 grouped CV (exchangeable control; Step 4.2).
- **No 3-tier cascade** (no natural family hierarchy). Only flat and 2-tier.

#### 3.3 CICIoT2023

- **Source:** search Kaggle for "CICIoT2023". Use a dataset that contains the original CSV part files (about 169 files named like `part-00xxx-....csv`) with a `label` column holding the **34** original labels. Record slug and version. If the one you find has fewer labels or pre-merged classes, stop and tell me.
- Label = `label` stripped; `"BenignTraffic"` → `"Benign"`.
- **Family map** (assert all 34 are mapped):
  - `DDoS`: labels starting with `DDoS-`
  - `DoS`: labels starting with `DoS-`
  - `Mirai`: labels starting with `Mirai-`
  - `Recon`: labels starting with `Recon-`, plus `VulnerabilityScan`
  - `Spoofing`: `MITM-ArpSpoofing`, `DNS_Spoofing`
  - `BruteForce`: `DictionaryBruteForce`
  - `Web`: `SqlInjection`, `CommandInjection`, `Backdoor_Malware`, `Uploading_Attack`, `XSS`, `BrowserHijacking`
  - `Benign`: `Benign`

  (If spelling differs slightly in your copy, adapt the dictionary, but print the full unique label list into `dataset_report.json` so I can check.)
- **Sampling:** `T = 100_000`, `f = 0.02`. Read with `chunksize=500_000`, float32.
- **Features:** all 46 numeric feature columns except `label`. **Main configuration drops `IAT`.** It has been reported to behave like a capture-time proxy. Sensitivity configuration "CIC+IAT" keeps it (flat LightGBM, 4 weightings, all runs).

#### 3.4 Edge-IIoTset

- **Source:** Kaggle dataset by the authors (search "Edge-IIoTset"; by Ferrag). File: `DNN-EdgeIIoT-dataset.csv`. Record slug and version.
- Label = `Attack_type` stripped; `"Normal"` → `"Benign"`. Expected 15 labels.
- **Drop** (identifiers, payloads, timestamps, ports): `frame.time, ip.src_host, ip.dst_host, arp.src.proto_ipv4, arp.dst.proto_ipv4, http.file_data, http.request.full_uri, icmp.transmit_timestamp, http.request.uri.query, tcp.options, tcp.payload, tcp.srcport, tcp.dstport, udp.port, mqtt.msg`, plus targets `Attack_label, Attack_type`.
- Remaining `object` columns → categorical. If a categorical column has more than 1,000 distinct values, drop it and record it.
- **Family map:**
  - `DDoS`: `DDoS_UDP, DDoS_ICMP, DDoS_TCP, DDoS_HTTP`
  - `InfoGathering`: `Port_Scanning, Fingerprinting, Vulnerability_scanner`
  - `MITM`: `MITM`
  - `Injection`: `SQL_injection, XSS, Uploading`
  - `Malware`: `Backdoor, Password, Ransomware`
  - `Benign`: `Benign`
- **Sampling:** `T = 100_000`, `f = 0.10`.

At the end of Step 3, each data-prep notebook writes to `/kaggle/working/`:

- `X.parquet` (features, float32 / category)
- `y.npy` (string labels)
- `groups.npy`
- `dataset_report.json`
- `splits.npz` (from Step 4)

Then use *Output → New Dataset* to turn it into a Kaggle dataset, e.g. `nids-processed-botiot`. All later notebooks read from there.

### Step 4. Splits

All of this lives in `src/common.py`. Copy this code; don't rewrite it from memory.

```python
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

def make_groups(X: pd.DataFrame) -> np.ndarray:
    """Identical feature vectors -> same group id."""
    h = pd.util.hash_pandas_object(X, index=False).values
    return pd.factorize(h)[0]

def make_dev_and_pool(y, groups, min_rows=100, seed=2026):
    """10% of groups -> development set (tuning only). Classes with < min_rows rows stay fully in the pool."""
    y = np.asarray(y)
    counts = pd.Series(y).value_counts()
    small = set(counts[counts < min_rows].index)
    eligible = np.where(~np.isin(y, list(small)))[0]
    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    _, dev_rel = next(sgkf.split(np.zeros(len(eligible)), y[eligible], groups[eligible]))
    dev = eligible[dev_rel]
    dev_groups = np.unique(groups[dev])
    pool = np.where(~np.isin(groups, dev_groups))[0]
    dropped = len(y) - len(dev) - len(pool)   # rows of small classes sharing a group with dev rows
    return dev, pool, dropped

def make_cv_runs(y_pool, g_pool, seed_base=1000):
    """2 repetitions x 5 folds; inside each, 25% of the non-test part is calibration -> 60/20/20."""
    runs = []
    for rep in range(2):
        outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed_base + rep)
        for fold, (trc, te) in enumerate(outer.split(np.zeros(len(y_pool)), y_pool, g_pool)):
            inner = StratifiedGroupKFold(n_splits=4, shuffle=True,
                                         random_state=seed_base + 100 + 10 * rep + fold)
            tr_rel, cal_rel = next(inner.split(np.zeros(len(trc)), y_pool[trc], g_pool[trc]))
            runs.append(dict(run_id=rep * 5 + fold, rep=rep, fold=fold,
                             train=trc[tr_rel], cal=trc[cal_rel], test=te))
    return runs

def assert_disjoint(run, groups):
    a, b, c = (set(groups[run[k]]) for k in ("train", "cal", "test"))
    assert not (a & b) and not (a & c) and not (b & c), "group leakage between splits"
```

#### 4.1 Development set
Call `make_dev_and_pool` once per dataset. The dev set is used **only** for Step 5 (tuning). It never appears in any reported number. Record `len(dev)`, `len(pool)`, `dropped` in `dataset_report.json`.

#### 4.2 Standard protocol (Bot-IoT, CICIoT2023, Edge-IIoTset, UNSW-random)
Call `make_cv_runs` on the pool, giving 10 runs. Within a repetition, test folds are disjoint, so **every pool row is tested exactly once per repetition**. That property is what makes the pooled FPR intervals in Step 10 honest. Call `assert_disjoint` on every run. Save all index arrays into `splits.npz` (keys like `run3_train`).

#### 4.3 UNSW-official protocol
- Test = the entire testing-set file (fixed).
- From the training-set file: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=1000)` → fold j's held-out part is the calibration set, the rest is training.
- Two model seeds per fold → runs `run_id = 5*s + j`, `s ∈ {0,1}`, 10 runs. (Model seed `10_000 + run_id` as always.)
- Groups are computed on both files together. Report the % of official-test rows whose feature vector also appears in the training file. Also compute every metric on a **deduplicated test** (test rows whose group does not appear in training) as a secondary result.
- No dev set is cut from UNSW-official. It uses the hyperparameters tuned on the UNSW-random dev set.

### Step 5. Tuning on the development set (and nowhere else)

Notebook `01_hpo_<dataset>`. Uses Optuna (TPE sampler, `seed=2026`), **30 trials per learner**, objective = mean **macro-F1 over all classes** with argmax prediction, measured by **3-fold StratifiedGroupKFold** on the dev set, with **balanced** class weights. Hyperparameters are tuned once per learner and then **frozen for all weighting schemes and topologies**. *Why:* if each weighting got its own tuning, you would not know whether a difference comes from the weighting or the tuning. Your old ablation had exactly that confound.

Search spaces:

| Learner | Parameters |
|---|---|
| LightGBM | `num_leaves` int log [15, 255]; `max_depth` ∈ {−1, 6, 8, 12}; `learning_rate` log [0.02, 0.2]; `min_child_samples` int log [5, 100]; `feature_fraction` [0.5, 1.0]; `bagging_fraction` [0.5, 1.0] with `bagging_freq=1`; `lambda_l2` log [1e-3, 10]; `n_estimators` up to 2000 with early stopping (50 rounds) on the held-out fold. The final `n_estimators` = median best iteration over the 3 folds of the best trial. |
| XGBoost | `max_depth` int [3, 12]; `learning_rate` log [0.02, 0.2]; `min_child_weight` log [1, 20]; `subsample` [0.5, 1]; `colsample_bytree` [0.5, 1]; `reg_lambda` log [1e-3, 10]; `n_estimators` up to 2000 with early stopping (50), as above. |
| Random Forest | `n_estimators` = 300 (CICIoT2023: 200, fixed); `max_depth` ∈ {10, 20, 30, None}; `min_samples_leaf` int [1, 10]; `max_features` ∈ {"sqrt", 0.3, 0.5}; `max_samples` = 0.5 (fixed, for speed). |
| MLP | Fixed architecture (Step 6). Grid only: `lr` ∈ {1e-3, 3e-4} × `dropout` ∈ {0.1, 0.3} (4 combinations instead of 30 trials). |

Then, with the tuned LightGBM:

- Grid `β ∈ {0.99, 0.999, 0.9999}` with `s = 1` → pick `β*` (best dev macro-F1).
- Grid `β ∈ {0.99, 0.999, 0.9999} × s ∈ {1.0, 1.25, 1.5}` → pick `(β**, s*)`.
- Ties: prefer smaller `s`, then `β = 0.999`.
- If `s* = 1.0`, the "cb_pow" scheme is identical to "cb". Then drop cb_pow everywhere and write that in Deviations. *(Honest outcome; it means power scaling was not needed.)*

Save everything to `hpo_best.json` (all trials too). These values are now frozen.

### Step 6. Models (the factorial design)

Class weights (in `common.py`):

```python
def class_weight_map(y_train, scheme, beta=None, s=1.0):
    classes, counts = np.unique(y_train, return_counts=True)
    K = len(classes)
    if scheme == "none":
        w = np.ones(K)
    elif scheme == "balanced":
        w = counts.sum() / (K * counts)
    elif scheme in ("cb", "cb_pow"):
        w = (1.0 - beta) / (1.0 - np.power(beta, counts.astype(float)))
        if scheme == "cb_pow":
            w = np.power(w, s)
    else:
        raise ValueError(scheme)
    w = w / w.mean()                      # mean weight = 1 (same scale for every scheme)
    return dict(zip(classes, w))

def sample_weights(y_train, wmap):
    return pd.Series(y_train).map(wmap).to_numpy(dtype=float)
```

Weight schemes `W = {none, balanced, cb(β*), cb_pow(β**, s*)}`. Weights are always computed **on the training part of the current run** (never on calibration or test).

Per run, train these models:

| Group | Models | Count |
|---|---|---|
| Flat learners | {LightGBM, XGBoost, RandomForest, MLP} × W | 16 |
| Imbalance baselines | SMOTE + LightGBM (no weights); BalancedRandomForest (imblearn, same tuned RF depth/leaf params, `n_estimators` as RF) | 2 |
| Cascades (LightGBM only, same tuned params at every stage) | 2-tier × W; 3-tier × W (not for UNSW) | 8 (UNSW: 4) |
| Sensitivity configs | flat LightGBM × W on BotIoT+agg / UNSW-noTTL / CIC+IAT | 4 (on that config) |

Exact definitions:

- **Categorical encoding** (fit on the training part of each run): for trees, categories → integer codes ordered by training frequency; unseen category → a new code `n_levels`. LightGBM receives these columns as `categorical_feature`. XGBoost and RF treat the codes as numbers. For the MLP: one-hot of the 30 most frequent training levels plus one "other" column.
- **Missing values:** LightGBM and XGBoost handle `NaN` natively. For RF, BRF, SMOTE and MLP, impute each numeric column with its **training median** for that run.
- **MLP:**
  - input: numeric features → `QuantileTransformer(output_distribution="normal", n_quantiles=1000, subsample=200_000, random_state=seed)` fit on train, plus the one-hot columns
  - layers: Linear(·,256) → ReLU → Dropout → Linear(256,128) → ReLU → Dropout → Linear(128,64) → ReLU → Linear(64,K)
  - loss: `CrossEntropyLoss(weight=<class weights from W in class order>)`
  - optimiser: AdamW (lr from grid, weight_decay 1e-4), batch 2048, at most 50 epochs
  - early stopping: patience 5 on weighted validation loss, using a 10% group-stratified split **of the training part** (not calibration)
  - output probabilities = softmax
  - runs on GPU (T4)
- **SMOTE + LightGBM:** use `SMOTENC` if the dataset has categorical columns, else `SMOTE`. `k_neighbors = min(5, n_min − 1)`, where n_min is the smallest class count in the training part. Oversample **only rare classes**, each up to 2% of the training size (`sampling_strategy` = dict {rare class: max(current count, round(0.02·n_train))}). Skip any class with fewer than 2 training rows. Apply SMOTE to the **training part only**, never to calibration or test.
- **2-tier cascade:**
  - Level 0: binary Benign vs Attack, trained on all training rows with weights from W computed on the binary labels.
  - Level 1: multiclass over attack classes, trained on attack rows only, with weights from W computed on those labels.
  - Inference: the decision rule (Step 7) is applied to L0's benign probability; flows judged "attack" get L1's argmax.
- **3-tier cascade:**
  - Level 0 as above.
  - Level 1: attack **family** classifier on attack rows.
  - Level 2: one classifier per family with ≥ 2 classes, trained on that family's rows. Families with one class map directly.
  - Inference uses hard routing.
  - Weights at every stage come from W on that stage's own labels.
- **Routing trace** (both cascades): for every rare class, on test, record how many of its flows were lost at L0 (sent to Benign), lost at L1 (wrong family; 3-tier only), wrong at the last stage, and correct. Save to `routing_trace.csv`. *Why:* this replaces the vague "starvation" story with measured mechanism.

> Word to use in the paper: **"routing-error propagation"**, not "sample starvation". The downstream models are trained on correctly routed data, so they are not starved during training. They are starved at inference, by upstream errors.

### Step 7. Decision rules (applied after training, cheap, in `common.py`)

Notation: for a model, `P` is the n×K probability matrix and `b` is the Benign column. The benign non-conformity score is `S(x) = 1 − P[x, b]`. `cal_benign_scores` = S on calibration rows whose true label is Benign; their count is `n`.

```python
from scipy.stats import binom

def gate_threshold(cal_benign_scores, alpha, rule, delta=0.05):
    """Returns (q, k, feasible). A flow is flagged as attack iff S(x) > q."""
    s = np.sort(np.asarray(cal_benign_scores, dtype=float))
    n = len(s)
    if rule == "percentile":                       # naive plug-in, no finite-sample correction
        return float(np.quantile(s, 1.0 - alpha)), None, True
    if rule == "conformal":                        # marginal guarantee: E[FPR] <= alpha
        k = int(np.ceil((n + 1) * (1.0 - alpha) - 1e-9))
    elif rule == "pac":                            # P(FPR > alpha) <= delta over the calibration draw
        ks = np.arange(1, n + 1)
        ok = binom.sf(ks - 1, n, 1.0 - alpha) <= delta
        k = int(ks[ok][0]) if ok.any() else n + 1
    else:
        raise ValueError(rule)
    if k > n:
        return None, k, False                      # infeasible: not enough benign calibration flows
    return float(s[k - 1]), k, True
```

(The `1e-9` protects against floating-point rounding pushing `ceil` up by one.)

Rules:

- **R0 (ungated):** flat: argmax over all classes including Benign. Cascade: L0 says benign if `P_L0[b] ≥ 0.5`.
- **R1 percentile, R2 conformal, R3 PAC (δ = 0.05):** flag attack iff `S(x) > q`; otherwise Benign.
- **α grid:** `{0.001, 0.005, 0.01, 0.02, 0.05}`. If a rule is infeasible for an α (for example Bot-IoT at α = 0.001 has n ≈ 150 < 999), record `feasible = False` and produce no metrics for that configuration. **Do not fall back to anything.** The infeasibility itself is a result: it tells operators how many benign calibration flows they need.

Attack-type assignment for flows flagged as attack (flat models only; cascades use their own stages with A0):

- **A0:** argmax of `P` over attack classes.
- **A1 (your old τ_k):** for each **rare** class k with at least 5 calibration rows, `τ_k = max(quantile_0.10(P_cal[y_cal==k, k]), 0.05)`; for all other classes `τ_k = 1`. Assign argmax of `P[:,k] / τ_k` over attack classes.
- **A2 (post-hoc logit adjustment, Menon et al. 2021):** `π_k` = training frequency of class k among attack rows. Score `log(P[:,k] + 1e-12) − t·log(π_k)`, argmax over attack classes. Choose `t ∈ {0, 0.25, 0.5, 0.75, 1.0}` by macro-F1 over attack classes on the **calibration attack rows**. Ties → smaller t.

Note on validity: A1 and A2 use calibration *attack* rows. The gate uses calibration *benign* rows. They don't interfere: the false-alarm guarantee depends only on the benign scores.

### Step 8. Metrics (in `common.py`, exact definitions)

For each (run, model, rule, α, assignment) configuration, compute on the test rows:

| Name | Definition |
|---|---|
| `benign_fpr` | #(true Benign predicted non-Benign) / #(true Benign) |
| `fp`, `n_benign` | the two counts above (always save the counts, not only the rate) |
| `detection_rate` | #(true attack predicted as any attack) / #(true attack) |
| per-class `precision, recall, f1` | `sklearn.metrics.precision_recall_fscore_support(labels=all_classes, zero_division=0)` |
| `macro_f1_all` | mean F1 over all classes, Benign included |
| `rare_macro_f1`, `rare_macro_recall`, `rare_macro_precision` | mean over rare classes present in test |
| `nonrare_attack_macro_f1` | mean F1 over non-rare attack classes |
| `mcc` | `sklearn.metrics.matthews_corrcoef` |
| `balanced_accuracy` | `sklearn.metrics.balanced_accuracy_score` |
| `pr_auc_<class>` (rare classes, flat models, R0 only) | `average_precision_score(y==k, P[:,k])` |

Also save the **full confusion matrix** (`labels=all_classes`) for every configuration. For classes with fewer than 30 test rows per run (for example Theft-Data_Exfiltration), the paper will report **pooled counts** (TP / N across the 5 folds of a repetition) with a Clopper–Pearson interval, never mean ± std. The confusion matrices make that possible.

### Step 9. Conformal validity and drift study (RQ5)

Notebook `03_validity_drift`. Uses UNSW-random, UNSW-official, CICIoT2023 and Edge-IIoTset. Bot-IoT is excluded (too few benign flows; say so).

**9.1 Exchangeable validity.** For flat LightGBM-cb, all three rules, every feasible α, each repetition:
- `pooled_fp = Σ fp` over the 5 folds, and `pooled_n = Σ n_benign`.
- Clopper–Pearson 95% CI with `statsmodels.stats.proportion.proportion_confint(pooled_fp, pooled_n, method="beta")`.
- Plot realised FPR (with CI) against nominal α on log–log axes, with the identity line. This is one of the paper's main figures.

**9.2 Theory check.** For the conformal rule, with continuous scores the realised FPR of one run is `FP ~ Binomial(n_benign_test, F)` with `F ~ Beta(n + 1 − k, k)`. For each dataset, simulate 100,000 draws of FP from this law using that dataset's actual `n`, `k` and `n_benign_test`, and overlay the histogram of the 10 observed FPRs. Do the same for PAC: check that the fraction of runs with FPR > α is ≤ δ (with only 10 runs this is descriptive; say so).

**9.3 Drift (UNSW-official).**
- Same as 9.1 but on the official split. Expect violation. Report it.
- **Drift diagnosis:** train a LightGBM classifier (default params, seed 2026) to tell *calibration-benign* rows from *official-test-benign* rows. Report 5-fold ROC-AUC (≈ 0.5 means no shift). Do the same on UNSW-random as the control. Also report the 10 features with the largest two-sample Kolmogorov–Smirnov statistic. **Drop PSI** (your PSI used 10 quantile bins on zero-inflated features, which collapse).
- **Recalibration experiment:** within each UNSW-official run, randomly permute the official-test benign rows (20 permutations, seeds 0 to 19). Take the first `m ∈ {100, 250, 500, 1000, 2000, 5000}` as a *labelled benign recalibration set*. Recompute `q` from **these m scores only**. Evaluate FPR and rare macro-F1 on the remaining test rows (all attacks plus the benign rows not used). Plot realised FPR vs m for each α, with the identity at α. *Why:* this turns your biggest weakness (the bound broke under drift) into a practical result: "an operator needs about m labelled benign flows to restore the budget".

**9.4 Unit test.** Keep `test_conformal_validity.py` and add one test for `gate_threshold` with rule `pac`. With i.i.d. Beta scores, n = 500, α = 0.01, δ = 0.05 and 20,000 draws, assert that the fraction of draws with FPR > α is ≤ 0.05 + 3·MC-SE. Put the result in the Supplementary.

### Step 10. Statistics (in `common.py`)

```python
from scipy import stats
from statsmodels.stats.multitest import multipletests

def corrected_ttest(a, b, n_train, n_test):
    """Nadeau-Bengio corrected resampled t-test over J paired runs (a, b are per-run metrics)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    J = len(d)
    se = np.sqrt((1.0 / J + n_test / n_train) * d.var(ddof=1))
    mean = d.mean()
    if se == 0:
        return dict(diff=mean, lo=mean, hi=mean, t=np.nan, p=1.0 if mean == 0 else 0.0)
    t = mean / se
    p = 2 * stats.t.sf(abs(t), J - 1)
    half = stats.t.ppf(0.975, J - 1) * se
    return dict(diff=mean, lo=mean - half, hi=mean + half, t=t, p=p)

def holm(pvals):
    return multipletests(pvals, method="holm")[1]
```

- `n_train` and `n_test` are the average numbers of training and test rows over the runs of that dataset.
- For UNSW-official, use the same function. It is conservative there, so state that.
- **Planned comparison family per dataset** (Holm-adjust within this family, on the primary metric at the primary operating point):
  1. flat-LGBM balanced vs none
  2. cb vs none
  3. cb_pow vs none (if it exists)
  4. 2-tier-cb vs flat-cb
  5. 3-tier-cb vs flat-cb (not UNSW)
  6. conformal vs percentile (flat-LGBM-cb, α = 0.01)
  7. XGB-cb vs LGBM-cb
  8. RF-cb vs LGBM-cb
  9. MLP-cb vs LGBM-cb
  10. SMOTE-LGBM vs LGBM-cb
  11. BRF vs LGBM-cb
- Also run a Wilcoxon signed-rank test on the same pairs, as a sensitivity check, in the Supplementary.
- Report every comparison as **difference [95% CI], adjusted p**. Never write "significant" without the adjusted p next to it.
- **Remove** the bootstrap-over-10-means CIs and the uncorrected paired t-tests from the paper completely.
- Present every other comparison (all α values, A1/A2, the sensitivity configs) descriptively, with no p-values. *Why:* testing everything turns the paper into a fishing trip.

### Step 11. Inference cost (RQ6)

Notebook `04_profile` (CPU, no accelerator). For each dataset, take the **run-0** models (flat LGBM-cb, XGB-cb, RF-cb, MLP-cb) and the run-0 test rows. **No synthetic data, ever.**

- **Single-flow latency:** 200 warm-up calls, then 2,000 calls of `booster.predict(row, num_threads=1)` (LightGBM) or the equivalent single-thread predict. Report **median and 99th percentile** in µs. Also report the full pipeline (gate + assignment) cost for one flow.
- **Batch throughput:** batch of 10,000 test rows, single thread, 20 repetitions → median flows/s. Then the same with 4 threads.
- **Model size:** bytes of `booster.save_model()` text file and of the pickled object.
- **Peak memory** during batch prediction (`tracemalloc` for Python-side, `psutil` RSS before/after).
- Save CPU model (from `lscpu`) next to the numbers.
- **Edge device:** if you have a Raspberry Pi 4 or 5, run the same `profile_cost.py` on it with the same model files and report both machines. If you don't, the paper must say "commodity CPU", and the words "edge gateway hardware" are removed from every table and caption. Both choices are fine; pretending is not.

### Step 12. Running it on Kaggle (free tier)

Kaggle limits change, so check the current ones on your account page. Plan for: 12 h maximum per session, about 4 CPU cores, about 30 GB RAM, 20 GB output, and a weekly GPU quota.

**Always run with *Save Version → Save & Run All (Commit)*.** Never leave a long job in the interactive editor. *Why:* interactive sessions die when idle; commits run in the background, and their outputs are kept.

Notebooks, in this exact order:

| # | Notebook | Accelerator | Input | Output dataset |
|---|---|---|---|---|
| 1 | `00_prep_botiot`, `00_prep_unsw`, `00_prep_ciciot`, `00_prep_edge` | None | raw Kaggle dataset + `nids-src` | `nids-processed-<ds>` |
| 2 | `01_hpo_<ds>` (4 notebooks) | None (MLP grid: GPU) | processed + src | `nids-hpo-<ds>` |
| 3 | `02_run_<ds>_lgbm` (flat + cascades + sensitivity configs) | None | processed + hpo + src | results |
| 4 | `02_run_<ds>_xgb` | None | same | results |
| 5 | `02_run_<ds>_rf` (RF + BRF) | None | same | results |
| 6 | `02_run_<ds>_mlp` | GPU T4 | same | results |
| 7 | `02_run_<ds>_smote` | None | same | results |
| 8 | `03_validity_drift` | None | processed (UNSW, CIC, Edge) + results of `02_run_*_lgbm` | results |
| 9 | `04_profile` | None | processed + src | results |

UNSW counts as two datasets for notebook 3 onwards (`unswrandom`, `unswofficial`).

**Smoke test first.** Every `02_run` script takes `--smoke`. In smoke mode it uses 2 runs and a 5% stratified subsample of the pool, and finishes in under 20 minutes. Run every notebook in smoke mode once. Check the outputs against the sanity checks below, and only then launch the full runs. *Why:* a bug found after 11 hours costs you a day; found after 15 minutes it costs you 15 minutes.

**Checkpointing.** After each (run, model) finishes, its results are written to disk immediately (Step 13 file layout). At start-up, the script skips any (run, model) whose output files already exist. If a session dies or would exceed 11 h:
1. The script stops starting new work at 11 h elapsed (check `time.time()` before each model).
2. Add the previous version's output as an input to the next version.
3. Copy the finished files into `/kaggle/working`.
4. Run again; it continues where it stopped.

Rough budget (if a notebook exceeds 11 h even with checkpointing, split it by run_id, 0 to 4 and 5 to 9):
- Bot-IoT (~240k rows): LGBM ~1 h, XGB ~1 h, RF ~2 h, MLP ~1 h GPU
- CICIoT2023 (~1M rows): LGBM ~4 h, XGB ~4 h, RF ~8–10 h (split it), MLP ~3 h GPU
- Edge-IIoTset (~550k rows): about half of CICIoT2023
- UNSW (~250k rows): like Bot-IoT, ×2 protocols

**Sanity checks after the smoke test (and again after the full run):**

1. `assert_disjoint` passed for every run (it is inside the code; a failure stops the run).
2. In every run, every rare class has at least 1 test row (otherwise tell me; the rare class may need special handling).
3. Conformal FPR at α = 0.05 on UNSW-random, CIC and Edge is roughly ≤ 5% (exact on average). If it is wildly off, the gate code is wrong.
4. `none`-weighted flat LGBM has lower rare recall than `balanced`. If the opposite happens, check the weights.
5. Each per-class row count in a run's confusion matrix equals the true test count.
6. No `NaN` in any metric of a feasible configuration.

### Step 13. Output files (so I can check them)

Every `02_run`, `03` and `04` notebook writes into `/kaggle/working/results/<dataset>/`:

| File | Content |
|---|---|
| `metrics_long.csv` | one row per (configuration, metric). Columns: `code_version, dataset, protocol, run_id, rep, fold, learner, weighting, topology, config_variant, rule, alpha, assign, feasible, metric, value`. `config_variant` ∈ {main, botiot_agg, unsw_nottl, cic_iat}. Per-class metrics use `metric = "recall__<class>"` etc. |
| `gate.csv` | `dataset, protocol, config_variant, run_id, learner, weighting, topology, rule, alpha, n_cal_benign, k, q, feasible, fp, n_benign_test` |
| `confusion/<run_id>__<model_id>.npz` | one array per configuration key `"<rule>__<alpha>__<assign>"`, plus `labels` |
| `routing_trace.csv` | `dataset, run_id, topology, weighting, rule, alpha, class, n_test, lost_L0, lost_L1, wrong_last, correct` |
| `train_log.csv` | `run_id, model_id, fit_seconds, n_train, n_cal, n_test, best_iter (if any)` |
| `recal.csv` (drift notebook) | `run_id, perm, m, alpha, fp, n_benign_eval, rare_macro_f1` |
| `drift_diag.json` | domain-classifier AUC (official and random), top-10 KS features |
| `cost.csv` | `dataset, learner, machine, metric, value` |
| `env.txt` | pip freeze + lscpu + platform |

Plus, from Steps 3 and 5: `dataset_report.json`, `splits.npz`, `hpo_best.json`.

Then `aggregate.py` (run locally or in a Kaggle notebook) reads only these files and writes `paper/tables/*.tex` and `paper/figures/*.pdf`. **No number goes into the paper unless `aggregate.py` produced it.**

**What to send me when you're done:**

1. The `results/` folder (zipped), all `dataset_report.json`, `hpo_best.json`, and `env.txt`.
2. The `analysis_plan.md` with its commit date and the Deviations section.
3. The notebooks (`.ipynb`) and the commit logs from Kaggle (the "Logs" tab, downloaded).
4. The output of `aggregate.py` (tables and figures).
5. The rewritten manuscript (Step 14).

If it is too big to send everything, send items 1 to 4 except the `confusion/` folder, and I'll tell you if I need it.

### Step 14. Rewriting the paper

Do this **after** the results are in. Write from the tables, not from memory.

#### 14.1 Structure (Scientific Reports order)
Title → Abstract → Introduction → Results → Discussion → Methods → References → Data availability → Code availability → Acknowledgements → Author contributions (CRediT) → Competing interests → (LLM-use statement inside Methods) → Supplementary Information.

Check the current Scientific Reports Guide to Authors for limits. As of my knowledge they are:
- title ≤ 20 words
- abstract ≤ 200 words, unstructured, no references
- main text about ≤ 4,500 words, excluding abstract, Methods, references and legends
- ≤ 8 display items
- legends ≤ 350 words each

#### 14.2 Display items (max 8)
1. **Fig. 1:** pipeline schematic (flat vs 2-tier vs 3-tier; where weighting, gate and assignment act; train / cal / test / dev).
2. **Table 1:** datasets: rows after sampling, classes, rare set with counts, benign count, duplicate %, label-conflict %, features.
3. **Fig. 2:** RQ1 + RQ2. Rare macro-F1 for weighting × topology, one panel per dataset, mean with corrected 95% CI.
4. **Fig. 3:** RQ3 + RQ4. Rare macro-recall vs realised benign FPR (operating curves over the α grid) for each learner and each rule.
5. **Fig. 4:** RQ5.
   - (a) realised vs nominal FPR, exchangeable vs official split, with Clopper–Pearson bands
   - (b) observed FPR vs the theoretical Beta–Binomial law
   - (c) recalibration curve, FPR vs m
6. **Table 2:** the primary operating point, all datasets: rare macro-F1, rare macro-recall/precision, benign FPR, macro-F1, MCC.
7. **Table 3:** the 11 planned comparisons: difference [95% CI], Holm-adjusted p.
8. **Fig. 5 or Table 4:** routing trace for rare classes (where cascades lose them) + per-class pooled counts for the tiniest classes. The cost table goes to the Supplementary unless there is space.

The old literature-comparison table moves to the Supplementary, and each claim in it must be checked against the cited paper.

#### 14.3 What the paper may claim (decide using the results, not hopes)

| If the results show… | Then the paper says… |
|---|---|
| H2 equivalence holds | "Once classes are weighted, cascade topology does not change rare-attack detection; a flat model is simpler and gives the gate a single score." |
| A cascade is better on some dataset | Say so, and use the routing trace to explain why (which class, which stage). Do not hide it. |
| H1 holds but the weighting schemes are similar to each other | "Weighting matters; which weighting matters little." That is still useful. |
| H4 equivalence (conformal ≈ percentile in F1) | The gate's value is the **auditable guarantee**, the **feasibility rule** (minimum benign calibration size n ≥ 1/α − 1 for conformal, more for PAC), and the **recalibration recipe**. Not accuracy. |
| Drift breaks the bound and recalibration fixes it with m flows | This becomes a main practical finding: report the m needed per α. |
| MLP or XGB beats LightGBM | Then the paper is learner-agnostic; LightGBM is no longer "the proposed model". Fine. |
| A1 (τ_k) helps rare recall but hurts precision | Report it as a trade-off knob in the Discussion. A2 is the principled alternative. |

The **contributions list** will then look like this (adapt to the results; maximum 4 items, no numbers inside the list):
1. A factorial evaluation separating weighting, topology, learner and decision rule across four IoT/network datasets, under group-aware splits that prevent duplicate leakage.
2. A measured account of where cascades lose rare attacks (routing-error propagation).
3. An empirical validity study of conformal and PAC false-alarm gates in NIDS: when the guarantee holds, when it is infeasible, and when it breaks.
4. A recalibration recipe quantifying how many labelled benign flows restore the false-alarm budget under drift.

#### 14.4 Writing rules
- **Abstract:** problem (1 sentence), what you did (2), at most 4 numbers from Table 2 / Fig. 4, one sentence of take-home. No CIs in the abstract.
- **Each number appears in Results once.** The Discussion interprets, it does not repeat.
- **No bold inside sentences.** Don't use: "decisive", "catastrophic", "rigorous", "strictly", "crucially", "SOTA", "exact" (unless a mathematical term), "novel".
- **Theorem 1 becomes "Proposition 1 (standard split-conformal validity; refs)"** with the one-line rank argument. Add the PAC version as Proposition 2 with its reference (Vovk 2012; Tong et al. 2018). Don't claim either as your result.
- **Terminology:** "rare class" is used only for the a-priori rare set. "Routing-error propagation" replaces "sample starvation". "Benign false-positive rate" replaces "edge FPR".
- **Limitations** must include:
  - offline datasets from testbeds
  - Bot-IoT's 477 benign flows
  - random (not temporal) splits except the UNSW-official drift test
  - exchangeability assumption
  - no adaptive adversary
  - CPU-only (or Pi) cost measurement
- **References:**
  - Every entry gets a DOI or a stable URL. Open each one and check the title, authors and year. Remove any you cannot verify.
  - Add the references listed in `review.md` §5.7.
  - Cite each of your own preprints once.
  - Target ≤ 60 references.
- **LLM disclosure:** if a language model helped write text or code, say so in Methods in one or two sentences (what it was used for; authors checked everything). Springer Nature requires this.
- **Data availability:** the four Kaggle slugs and versions plus original dataset DOIs/URLs.
- **Code availability:** GitHub URL + Zenodo DOI of the tagged release that produced the paper (connect GitHub to Zenodo, make a release, cite the DOI).

---

## Part 3. Final checklist before you send results to me

- [ ] `analysis_plan.md` committed **before** the first full run; Deviations filled honestly.
- [ ] Old scripts deleted; no hard-coded paths; no persona or "Q1 plan" comments.
- [ ] All four `dataset_report.json` exist; the label sets matched the asserts; UNSW row counts asserted.
- [ ] Bot-IoT uses composite labels, 18 features, HTTP **not** subsampled.
- [ ] Dev set used only for tuning; hyperparameters, β, s frozen before the CV runs.
- [ ] Every run passed `assert_disjoint`.
- [ ] Smoke tests run and sanity checks passed before the full runs.
- [ ] All configurations in Step 6 trained for all 10 runs (or the gap is listed in Deviations).
- [ ] Validity/drift notebook done, including recalibration and domain-classifier AUC.
- [ ] Cost measured on real models only; "edge" wording matches the hardware actually used.
- [ ] `aggregate.py` produced every table and figure; no hand-typed numbers.
- [ ] Manuscript rewritten to Step 14; references verified; LLM statement added; real repository + DOI.

One last thing. When the numbers come in, some of them will be less impressive than the ones in the current draft. That is expected and fine. The current numbers look good partly *because* of leakage, the definition of "rare", and tuning on test. Smaller numbers you can defend are worth far more than big numbers a reviewer can take apart in an afternoon. Bring me what you get, all of it, and we'll build the story from there.
