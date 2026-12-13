# Reproduction de Gzip beats BERT 

Group members : Nouran Snoussi, Grevy Joner Rincon Mejia 

Paper : Gzip beats BERT

Zhiying Jiang, Matthew Yang, Mikhail Tsirlin, Raphael Tang, Yiqin Dai, Jimmy Lin. 2023. "Low-Resource" Text Classification: A Parameter-Free Classification Method with Compressors. In Findings of the Association for Computational Linguistics: ACL 2023, Toronto, Canada, pp. 6810–6828. https://doi.org/10.18653/v1/2023.findings-acl.426
code: https://github.com/bazingagin/npc_gzip
critique: Ken Schutte. 2023. Bad numbers in the "gzip beats BERT" paper? Blog post, 17 July 2023. https://kenschutte.com/gzip-knn-paper/

## Introduction



## What the study is about

*Steps 1 and 2 of the instructions: AI-free, short answers, in your own words.*

### Research question and results

- **Main research question or hypothesis, and why it is significant:** 
Can a simple, training-free method (gzip compression distance + k-nearest neighbours) match deep learning models such as BERT on text classification ? It matters because deep models need GPUs, large training sets and tuning, whereas this method is lightweight and parameter-free, which is attractive for low-resource settings (small datasets, under-represented languages).

- **Gap addressed and prior work it builds upon or differs from:** 
Earlier compressor-based classifiers (Frank et al. 2000; Teahan & Harper 2003; Marton et al. 2005) estimated the cross-entropy of a document under a class model. They were evaluated on small datasets (20News, Reuters-10), were never compared with deep learning, and none combined information distance with kNN for k > 1 on topic classification. The paper builds on the Normalized Compression Distance (Li et al. 2004) and is the first, according to the authors, to use NCD + kNN on large datasets and to compare it with neural models.


- **Primary objectives, and secondary or exploratory questions (if any):** 
Primary: show that gzip+kNN is competitive with non-pretrained neural networks in-distribution, and beats BERT out-of-distribution and in the few-shot setting.
Secondary: effect of the compressor (bz2, lzma, zstd), link between compression ratio and accuracy, comparison with the cross-entropy compressor method, effect of vocabulary size.

- **Key results:** 
Competitive with non-pretrained deep models on 6 of 7 in-distribution datasets (clearly worse on YahooAnswers: 0.638 vs 0.768 for BERT; BERT is actually above gzip on all 7). Outperforms BERT and mBERT on all 5 OOD datasets (e.g. KirundiNews 0.905 vs 0.879) and is much better in few-shot settings (e.g. 5-shot KirundiNews 0.541 vs 0.386 for BERT).
Critique (Schutte 2023): the reported accuracy is a top-2 accuracy, and several datasets have train/test contamination, so some key results are not supported by the numbers we checked.
For example, on KirundiNews the reported 0.905 falls to 0.858 with a standard k = 1 accuracy (Schutte 2023), i.e. below BERT (0.879).

### What reproducing requires

- **Data, source code, software and inputs:** 
The code is open (MIT licence, github.com/bazingagin/npc_gzip, folder original_codebase). Its requirements.txt pins: datasets 2.13.1, numpy 1.21.6, pathos 0.3.0, scikit-learn 1.0.2, scipy 1.7.3, torch 1.13.1, torchdata 0.5.1, torchtext 0.14.1, tqdm 4.65.0, Unidecode 1.3.6; the README asks for Python 3.7.
Datasets are public: AG News, DBpedia, SogouNews and YahooAnswers via torchtext; 20News via scikit-learn; SwahiliNews via HuggingFace. KinyarwandaNews and KirundiNews are credited in Appendix B to the GitHub corpus of Niyongabo et al. (2020), but the original code loads the HuggingFace version (kinnews_kirnews, data.py line 287), as Schutte does. DengueFilipino is on HuggingFace according to the paper, but the original loader reads local CSV files that the code does not download. R8, R52 and Ohsumed are not downloaded by the code either (--data_dir must be given), so we could not reproduce those columns of Table 3 with certainty: their exact version is unknown (see issue #17).
The repository contains only the gzip+kNN code (compressors, data loading, experiments, main script) and no deep-learning library (no transformers in requirements.txt): the neural baselines (BERT, LSTM, HAN...) cannot be reproduced, so we take their numbers from the paper.

- **Methods and algorithms:**
 Standard components: gzip, the Normalized Compression Distance of Li et al (2004) and a kNN vote. The only hyper-parameter, k = 2, is given (Appendix C); the paper also tests bz2, lzma and zstd. Neural baselines' hyper-parameters are listed in Appendix C but were tuned on the test set.

- **Material resources:** 
No GPU is needed for gzip+kNN, only CPUs. The authors report using 8 cores and about 30 minutes for the full AGNews distance matrix, 2 days for DBpedia and SogouNews, and 6 days for YahooAnswers. Our reproduction ran on a machine with 8 CPU cores, 7 GB RAM and no GPU (about 19,000 NCD computations per second). We reproduced the gzip results of Table 5 on full data for KinyarwandaNews, KirundiNews, SwahiliNews and DengueFilipino. SogouNews and the large datasets of Table 3 would take weeks, the few-shot experiments and the neural baselines were not reproduced (the repository has no code for them).

### Ambiguities and variability factors

**Ambiguities / vague descriptions**
1. Metric: the main text says "accuracy", but Appendix C says the reported value is the "maximum possible accuracy" for k = 2. In the code (calc_acc with rand=False, and combine_dis_acc_single), a tie between two classes counts as correct if either class is the true one, and the prediction is then set to the true label (top-2 accuracy), whereas the paper's Listing 1 outputs a single predicted class per test sample. Random tie-breaking exists (--random option, main_text.py line 125, passed to calc_acc at line 96), but Schutte (2023) shows that the paper's numbers correspond to the top-2 rule. Appendix C says the same rule applies to all non-parametric methods, including the W2V and SentBERT baselines.

2. Tie-breaking for kNN is not described in the paper: Listing 1 predicts with max(set(top_k_class), key=top_k_class.count), which does not say what happens when two classes have the same count.

3. DengueFilipino: Table 1 reports 4K training and 500 test samples, but the paper's 0.998 can only be obtained when the test set is a copy of the training set (Schutte 2023, confirmed by our runs). On the real test set served today (500 rows, 346 after the loader drops unlabelled tweets), the original code gives 0.945. Appendix B says one label is picked at random for multi-label tweets; the code (load_filipino) keeps the first label and drops unlabelled tweets, leaving 3,181 training and 346 test samples.

4. Train/test overlap: Schutte (2023, part 2) finds that 90.4% of the unique test texts of KirundiNews and 23.8% of those of KinyarwandaNews also appear in the training set. In our runs (scripts/score.py), 85.9% (KirundiNews) and 52.3% (KinyarwandaNews) of all test samples, duplicates included, have their text in the training set. The figures are not directly comparable: Schutte counts unique (text, label) pairs, whereas our scores.json counts texts, over all test samples.

5. Neural baselines: hyper-parameters were grid-searched using the test set; the authors say this "only overestimates" accuracy, and their baseline code is not available.

6. Preprocessing and versions: 20News is loaded with fetch_20newsgroups without removing headers, footers or quotes. The paper says DBpedia comes from torchtext 0.11, but requirements.txt pins torchtext 0.14.1.

7. Ohsumed, R8, R52: not downloaded by the repository (--data_dir must be given; issue #17). For Ohsumed the authors cite the split of Yao et al. (2019), but --dataset Ohsumed makes a random 90/10 split without a seed (Ohsumed_single is presumably the right option); for R8/R52 the loader expects train.txt/test.txt but the source is not given. Schutte (2023) could not match the paper's numbers exactly on these datasets.

8. YahooAnswers: paper reports 0.638, an independent re-implementation gets 0.622; the difference is unexplained.

9. No random seed is set: np.random.seed(6) is commented out (main_text.py, line 21), and the per-class subsampling (np.random.choice, data.py lines 428, 477, 525), the Ohsumed split (random.random, data.py line 202) and the random tie-breaking (random.choice, experiments.py line 235) are all unseeded.

10. The default run is a balanced subsample (100 train and 100 test examples per class), not the full test set, so its accuracy is not comparable with the paper's tables; it also fails if a class has fewer examples than requested (data.py, np.random.choice with replace=False).

11. The paper's Listing 1 sorts distances with np.argsort, and the released code does so too (experiments.py lines 213 and 280), but combine_dis_acc_single uses np.argpartition (line 326). When distances are equal, the two functions may order tied neighbours differently.

12. Duplicates: according to Schutte (2023, part 2), 45.9% of the KinyarwandaNews and 51.5% of the KirundiNews training examples are duplicated (text, label) pairs; the paper does not mention any de-duplication.

13. Identical texts with different labels give equal distances, so the prediction depends on the order of the data. Schutte (2023) shows examples in DengueFilipino (e.g. "Monday sickness ?" with labels 0, 2 and 4); in our runs, 109 training texts of KinyarwandaNews and 34 of KirundiNews carry conflicting labels.

**Variability factors**
- Random seeds: choice of the few-shot samples, random label for DengueFilipino, random tie-breaking.
- Order of data points (ties in distance values).
- k, tie-breaking rule, compressor (gzip, bz2, lzma, zstd).
- Dataset versions and cleaning (duplicates, leakage).
- Size of the training/test subset.
- Software environment (Python, zlib, library versions) and hardware (cores).

## Reproducibility

### Scope

We reproduce the gzip results of **Table 5 (low-resource datasets, full data)**:
KinyarwandaNews, KirundiNews, DengueFilipino and SwahiliNews, with the full training and test sets. This is the table behind the claim that gzip beats BERT. The method compares every test text with every training text, so its cost is n_test × n_train NCD computations. We measured about 19 000 per second on our machine (8 CPU cores, 7 GB RAM, no GPU):

| Dataset | NCD computations | Estimated time | Status |
|---|---|---|---|
| KirundiNews, DengueFilipino | 3–13 M | 3 min | done |
| KinyarwandaNews | 72 M | 1 h | done |
| SwahiliNews | 163 M | 2.5 h | done |
| 20News (Table 3) | 85 M | 1–3 h (long texts) | feasible, not done |
| R8, R52, Ohsumed (Table 3) | 7–17 M | minutes | data not shipped by the code ([issue #17](https://github.com/bazingagin/npc_gzip/issues/17)) |
| AG News (Table 3) | 912 M | ~13 h | feasible overnight, not done |
| SogouNews, DBpedia, YahooAnswers | 27–84 G | 2 to 7 weeks | out of reach |

The baselines (BERT, mBERT, LSTM…) are not reproduced: the repository contains no code for them, and BERT would need a GPU. We compare with the values printed in the paper.

### How to reproduce the results

1. **Requirements**
   - Docker; about 5 GB of disk (image and distance matrices); no GPU.
   - Inside the image: Python 3.7.17 and the exact versions of `original_codebase/requirements.txt` (datasets 2.13.1, numpy 1.21.6, torch 1.13.1, torchtext 0.14.1, …). The full list actually installed is saved in [results/env/pip-freeze.txt](results/env/pip-freeze.txt).
   - Choices we made:
     - original code pinned at commit `928659e` (last commit of the repository);
     - torch installed from the **CPU** wheel index (`1.13.1+cpu`): the method never uses the GPU, torch is only imported by torchtext;
     - DengueFilipino: the original loader reads local CSV files that the code does not download. We take them from the Hugging Face repository `jcblaise/dengue_filipino` (`dengue_raw.zip`, SHA-256 checked in [scripts/prepare_data.sh](scripts/prepare_data.sh)). See *Deviations* for the two variants (`filipino_2023` and `filipino_2024`).

2. **Setting up the environment**
   ```bash
   docker build -t gzip-repro .
   ```

3. **Reproducing the results**
   ```bash
   docker run --rm -u "$(id -u):$(id -g)" -v "$(pwd):/work" gzip-repro            # all runs
   docker run --rm -u "$(id -u):$(id -g)" -v "$(pwd):/work" gzip-repro \
     bash scripts/run_all.sh kirnews                                              # one run
   ```
   For each run, [scripts/run_dataset.sh](scripts/run_dataset.sh):
   1. computes the gzip distance matrix with the **unmodified** original code (`main_text.py --record --para --all_train --all_test`), saved in `work/<run>/`;
   2. scores it with the **original** accuracy code (`--record --score`, k=2): `results/<run>/original_score.log`;
   3. re-scores the **same** distances with [scripts/score.py](scripts/score.py): the original rule (sanity check), kNN with random tie-breaking (10 seeds) and with tie-breaking by decrementing k, for k ∈ {1, 2, 3, 5}, plus statistics on duplicates and train/test overlap: `results/<run>/scores.json`.

   [scripts/make_table.py](scripts/make_table.py) then writes [results/summary.md](results/summary.md). Running times are in `results/<run>/record.time.log`.

   Expected running time on 8 cores (the original code uses 6 processes): KirundiNews 3 min, DengueFilipino 2.5 min (`filipino_2023`) and 20 s (`filipino_2024`), KinyarwandaNews 57 min, SwahiliNews 2 h 30 (peak memory 1.1 GB). The distance matrices take 1.9 GB in `work/`.

4. **Automation (bonus)**
   - [.github/workflows/reproduce.yml](.github/workflows/reproduce.yml) builds the image, reproduces KirundiNews and both DengueFilipino variants on every push that touches the environment or the scripts, checks that the paper's numbers are obtained again, and uploads `results/` as an artifact. The long runs can be started by hand (`workflow_dispatch`, input `runs`).

### Reproduced results

All numbers below come from **one** distance matrix per run, computed by the original code. Only the way neighbours are turned into a prediction changes. The full tables are in [results/summary.md](results/summary.md).

| Result (table/figure of the paper) | Original | Reproduced | Comment |
|------------------------------------|----------|------------|---------|
| Table 5, KinyarwandaNews, gzip, Full | 0.891 | 0.891 | Reproduced exactly (Schutte: 0.891). Real kNN: k=1 0.835 (Schutte: 0.835), below BERT (0.838); k=3 0.843, slightly above BERT. |
| Table 5, KirundiNews, gzip, Full | 0.905 | 0.906 | Reproduced (Schutte also gets 0.906). |
| Table 5, DengueFilipino, gzip, Full (test = train, as in 2023) | 0.998 | 1.000 | Reproduced (Schutte: 1.000). The 0.002 gap is not explained. |
| Table 5, DengueFilipino, gzip, Full (real test set) | 0.998 | 0.945 | Same code on the real test set served today (500 rows, 346 after the loader drops unlabelled tweets). |
| Table 5, SwahiliNews, gzip, Full | 0.927 | 0.927 | Reproduced exactly (Schutte: 0.927). Real kNN: k=1 0.850 (Schutte: 0.850), well below BERT (0.897). |

**Does gzip beat BERT once accuracy is computed properly?** Same distances, real kNN prediction (one label per test sample, numpy's default tie order as in the original code):

| Dataset | BERT (Table 5) | gzip, paper metric (top-2) | gzip k=1 | gzip k=2, random tie | gzip k=3 | gzip k=5 | Best gzip > BERT? |
|---|---|---|---|---|---|---|---|
| KinyarwandaNews | 0.838 | 0.891 | 0.835 | 0.820 | 0.843 | 0.837 | barely (k=3: +0.005) |
| KirundiNews | 0.879 | 0.906 | 0.858 | 0.810 | 0.794 | 0.807 | no |
| DengueFilipino (real test) | 0.979 | 0.945 | 0.864 | 0.846 | 0.884 | 0.893 | no |
| SwahiliNews | 0.897 | 0.927 | 0.850 | 0.843 | 0.883 | 0.887 | no |

**Comment.** The numbers of the paper are reproduced to within 0.002 with the original code. This only shows that the code computes what the authors say it computes. The claim that gzip beats BERT on low-resource languages does not hold up:

- **Accuracy metric.** With k=2, a test sample counts as correct when *either* of its two neighbours has the right label (Appendix C: "we report the maximum possible accuracy"). That is a top-2 score, which a real classifier cannot reach, because it must output one label. With a real kNN prediction on the same distances, accuracy drops by 5 to 8 points (KinyarwandaNews 0.891 → 0.835, KirundiNews 0.906 → 0.858, SwahiliNews 0.927 → 0.850), and gzip falls **below BERT on every dataset with k=1** (for DengueFilipino, on the real test set; KinyarwandaNews: 0.835 vs 0.838, essentially on par). Even choosing the best k afterwards (which is itself optimistic, since k is chosen on the test set), gzip only passes BERT on KinyarwandaNews, by 0.005. Schutte's numbers are obtained again exactly (k=1: 0.835, 0.858, 0.850).
- **Data.** In 2023, DengueFilipino's test set was a copy of its training set, so a 1-NN finds each test tweet itself. On the real test set, gzip k=1 gets **0.864**, against 0.979 for BERT. KirundiNews has the same problem to a lesser degree: 85.9% of its test samples (duplicates included) have their text in the training set.
- **Tie order.** Many training texts are duplicates, so many distances are exactly equal (35% of KirundiNews test samples have a tied nearest neighbour). Changing only the sorting algorithm (stable sort instead of numpy's default) moves KirundiNews k=1 from 0.858 to 0.892, and the paper's metric from 0.906 to 0.927.

### Deviations and challenges

- **DengueFilipino changed after the paper.** Until early 2024 the Hugging Face loader of `dengue_filipino` read `train.csv` for the test split too (fixed by commit `59af6924a4`, "Fix the file pointer in Dataset Loading for Test Split"). The paper (2023) was therefore evaluated on a test set equal to its training set (4015 = 4015), which explains its ~100% accuracy. We run both: `filipino_2023` (test := train, the setting of the paper) and `filipino_2024` (the real 500-row test set served today).
- **The paper contradicts itself on DengueFilipino.** Table 1 says 4K training and **500 test** samples, but the 0.998 of Table 5 can only be obtained with test = train: on the real test set (500 rows, 346 after the loader drops unlabelled tweets), the original code gives 0.945 (`filipino_2024`).
- The raw Filipino data is **multi-label** (1 039 of the 4 015 training tweets have several labels, 834 have none). The original loader (`load_filipino`) keeps the first label and drops the unlabelled tweets, so we get 3 181 training and 346 test samples instead of the 4K and 500 of Table 1. The paper does not say so. This probably explains why our k=2 random-tie score on `filipino_2023` (0.925) differs from Schutte's (0.851): he loaded the Hugging Face version (4 015 rows), where the label of each tweet is derived differently, and he notes texts that appear with conflicting labels. We have none, because the original loader assigns labels deterministically.
- **Environment rot.** The README of the original code asks for Python 3.7, so we use the official `python:3.7.17-slim-bullseye` image. Its Debian 11 base is end-of-life and `apt-get install` failed with 404 errors on `deb.debian.org`. We switched apt to `snapshot.debian.org` frozen at 2023-09-19 (the lines are already in the image, commented out), and pinned the image by digest.
- **Unpinned transitive dependencies.** `requirements.txt` pins only the direct dependencies. In 2026, pip resolved the others to 2024–2026 releases (`certifi 2026.11`, `pytz 2026.6`, `xxhash 3.6.1`…). `xxhash 3.6.1` has no Python 3.7 wheel anymore, so pip tried to compile it and the build failed. We pin all transitive dependencies to versions released by July 2023 in [constraints-2023.txt](constraints-2023.txt) and forbid source builds (`--only-binary=:all:`). The versions actually installed are in [results/env/pip-freeze.txt](results/env/pip-freeze.txt).
- **Running the container as a non-root user** (so that results are not owned by root) makes git refuse to read the root-owned clone ("dubious ownership"). We record the commit at build time instead.
- **Ties in distances change the results.** Duplicated texts produce exactly equal NCD values: on KirundiNews, the nearest training distance is shared by several training samples for 35% of the test samples. The original code orders neighbours with `np.argsort` (default quicksort, not stable), so which tied neighbour comes first is an implementation detail. With a stable sort on the same distances, the paper's metric goes from 0.906 to 0.927 and kNN k=1 from 0.858 to 0.892. This is not a random effect (numpy's sort is deterministic), but it depends on the sort algorithm and on the order of the training set (the effect is small on SwahiliNews, 0.850 to 0.851, and slightly negative on KinyarwandaNews, 0.835 to 0.832).
- Two small gaps remain unexplained: KirundiNews (paper 0.905, ours and Schutte's 0.906) and DengueFilipino (paper 0.998, ours and Schutte's 1.000). Schutte (2023) observes the same two gaps and does not explain them either.

### Is the original study reproducible?

**The numbers: yes. The conclusion: no.**

- **The numbers are reproducible**, with effort. With the authors' code and data, we get the four gzip results of Table 5 (full data) again to within 0.002: 0.891, 0.906, 1.000 (paper: 0.998) and 0.927. Getting there was not frictionless. We needed to freeze apt at a 2023 snapshot, pin about 35 transitive dependencies that `requirements.txt` leaves open, and rebuild the 2023 state of DengueFilipino by hand, because the Hugging Face loader was fixed after the paper. Without those steps, the environment does not build anymore and the Filipino result changes from ~1.0 to 0.945.
- **The main conclusion, "gzip beats BERT on low-resource languages", is not supported.** It rests on two problems that our runs confirm:
  1. a top-2 accuracy presented as an accuracy: with a real kNN, gzip is below BERT on all four datasets (k=1; for DengueFilipino, on the real test set; KinyarwandaNews: 0.835 vs 0.838, essentially on par), and above it only once, by 0.005, with the best k chosen afterwards;
  2. contaminated test sets: DengueFilipino's test set was its training set, and 86% of the KirundiNews test samples and 52% of the KinyarwandaNews test samples have their text in the training set.
- **Factors that explain the differences:** the accuracy rule (top-2 vs. one prediction), the version of the data (Filipino 2023 vs. 2024), the data loader (multi-label tweets reduced to one label, unlabelled ones dropped), and the order of tied neighbours (up to 3.4 points on KirundiNews from the sorting algorithm alone). None of them is random: each one is deterministic, but the paper does not document it.
- **What we did not reproduce:** the baselines (BERT, mBERT, LSTM…), because the repository has no code for them, so we compare with the values printed in Table 5. We also did not reproduce the large datasets of Table 3 and SogouNews (days to weeks of CPU time with the original code), or the few-shot experiments.
- The BERT and other baseline numbers are copied from the paper, not reproduced, and Appendix C states that their hyper-parameters were tuned on the test set, which can only overestimate them. Our comparison therefore holds for the values as printed in the paper.

## Replication protocol

This year the replication is designed, not necessarily executed. Mainly reuse what you observed during the reproduction, but feel free to be "out of the box".

### Variability factors

| Variability factor | Possible values | Why it is worth considering |
|--------------------|-----------------|-----------------------------|
| *...*              | *...*           | *...*                       |

**Constraints across factors:** *TODO*

### Feature model of the replication

*TODO*

### Hypotheses and expected results

| Variation | Hypothesis | Expected result | Deviation indicating fragility |
|-----------|------------|-----------------|--------------------------------|
| *...*     | *...*      | *...*           | *...*                          |

### Replication executed (optional)

*TODO*

## Conclusion

*TODO*

## AI usage statement

*TODO: *

| Tool and model | Used for | What you checked |
|----------------|----------|------------------|
| | | |
| | | |
