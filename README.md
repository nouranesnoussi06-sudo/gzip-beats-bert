# Reproduction de Gzip beats BERT 

Group members : Nouran Snoussi, Grevy Joner Rincon Mejia 

Paper : Gzip beats BERT

Zhiying Jiang, Matthew Yang, Mikhail Tsirlin, Raphael Tang, Yiqin Dai, Jimmy Lin. 2023. "Low-Resource" Text Classification: A Parameter-Free Classification Method with Compressors. In Findings of the Association for Computational Linguistics: ACL 2023, Toronto, Canada, pp. 6810–6828. https://doi.org/10.18653/v1/2023.findings-acl.426
code: https://github.com/bazingagin/npc_gzip
critique: Ken Schutte. 2023. Bad numbers in the "gzip beats BERT" paper? Blog post, 17 July 2023. https://kenschutte.com/gzip-knn-paper/

## Introduction

This project reproduces and analyses "Low-Resource" Text Classification: A Parameter-Free Classification Method with Compressors (Jiang et al., 2023). The paper claims that a gzip compression distance combined with a k-nearest-neighbour vote, with no training and no GPU, matches or beats BERT on several datasets. We reproduced the gzip results of Table 5 (KinyarwandaNews, KirundiNews, SwahiliNews, DengueFilipino) with the authors' code in a Docker environment and obtained their numbers to within 0.002. Following Schutte (2023), we then show that these numbers come from a top-2 accuracy and that several test sets overlap with their training sets: with a standard 1-NN prediction, gzip falls below or level with BERT on the four datasets. Finally, we designed a replication protocol based on these observations and executed a small part of it: a bag-of-words baseline and a cleaned test set.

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

We reproduce the gzip results of Table 5 (full data) on KinyarwandaNews, KirundiNews, DengueFilipino and SwahiliNews. This is the table used for the "gzip beats BERT" claim. The method compares every test text with every training text, so the big datasets take too long on our machine (8 CPU cores, 7 GB RAM, no GPU, about 19,000 distance computations per second).

| Dataset | NCD computations | Estimated time | Status |
|---|---|---|---|
| KirundiNews, DengueFilipino | 3–13 M | 3 min | done |
| KinyarwandaNews | 72 M | 1 h | done |
| SwahiliNews | 163 M | 2.5 h | done |
| 20News (Table 3) | 85 M | 1 h 23 (long texts) | done (needed a memory fix, see *Deviations*) |
| R8, R52, Ohsumed (Table 3) | 7–17 M | minutes | data not shipped by the code ([issue #17](https://github.com/bazingagin/npc_gzip/issues/17)) |
| AG News (Table 3) | 912 M | ~13 h | possible overnight, not done |
| SogouNews, DBpedia, YahooAnswers | 27–84 G | 2 to 7 weeks | out of reach |

We did not reproduce the baselines (BERT, mBERT, LSTM...) because the repository has no code for them. We use the numbers given in the paper.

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
   1. computes the gzip distance matrix with the **unmodified** original code (`main_text.py --record --para --all_train --all_test`), saved in `work/<run>/`. Only exception: for 20News we apply a one-line memory fix to a copy of the code (see *Deviations*);
   2. scores it with the **original** accuracy code (`--record --score`, k=2): `results/<run>/original_score.log`;
   3. re-scores the **same** distances with [scripts/score.py](scripts/score.py): the original rule (sanity check), kNN with random tie-breaking (10 seeds) and with tie-breaking by decrementing k, for k ∈ {1, 2, 3, 5}, plus statistics on duplicates and train/test overlap: `results/<run>/scores.json`.

   [scripts/make_table.py](scripts/make_table.py) then writes [results/summary.md](results/summary.md). Running times are in `results/<run>/record.time.log`.

   Expected running time on 8 cores (the original code uses 6 processes): KirundiNews 3 min, DengueFilipino 2.5 min (`filipino_2023`) and 20 s (`filipino_2024`), KinyarwandaNews 57 min, SwahiliNews 2 h 30 (peak memory 1.1 GB), 20News 1 h 23. The distance matrices take 1.9 GB in `work/`.

   Independent re-run. We re-ran KirundiNews and KinyarwandaNews ourselves with the Docker setup on another computer and obtained exactly the numbers of results/kirnews/scores.json and results/kinnews/scores.json (KirundiNews: paper metric 0.9057, 1-NN 0.858, 1-NN with stable tie order 0.892; KinyarwandaNews: paper metric 0.891, 1-NN 0.835, 1-NN with stable tie order 0.832). KirundiNews took 3 min 14 s (about 3.5 cores used on average, peak memory 0.39 GB); KinyarwandaNews shows 3 h 01 min of wall-clock time because our computer was switched off for part of the run; its CPU time (18,458 s at 540% CPU) corresponds to about 57 min of computation, as on the first machine (peak memory 1.07 GB). Our timing logs are in results/replication/. SwahiliNews and DengueFilipino were not re-run by us.


4. **Automation (bonus)**
   - [.github/workflows/reproduce.yml](.github/workflows/reproduce.yml) builds the image, reproduces KirundiNews and both DengueFilipino variants on every push that touches the environment or the scripts, checks that the paper's numbers are obtained again, and uploads `results/` as an artifact. The long runs can be started by hand (`workflow_dispatch`, input `runs`).

### Reproduced results

All the numbers below come from the same distance matrix for each dataset, computed with the original code. Only the way we get a prediction from the neighbours changes. Full tables: [results/summary.md](results/summary.md).

| Result (table/figure of the paper) | Original | Reproduced | Comment |
|------------------------------------|----------|------------|---------|
| Table 5, KinyarwandaNews, gzip, Full | 0.891 | 0.891 | Same as the paper and Schutte. |
| Table 5, KirundiNews, gzip, Full | 0.905 | 0.906 | Schutte also gets 0.906. |
| Table 5, DengueFilipino, gzip, Full (test = train, as in 2023) | 0.998 | 1.000 | Schutte also gets 1.000. |
| Table 5, DengueFilipino, gzip, Full (real test set) | 0.998 | 0.945 | Same code, with the real test set available today. |
| Table 5, SwahiliNews, gzip, Full | 0.927 | 0.927 | Same as the paper and Schutte. |
| Table 3, 20News, gzip | 0.685 | 0.685 | Same as the paper and Schutte. |

We then computed the accuracy with a normal kNN (one label per test sample), on the same distances:

| Dataset | BERT (Table 5, Table 3 for 20News) | gzip, paper metric (top-2) | gzip k=1 | gzip k=2, random tie | gzip k=3 | gzip k=5 | Best gzip > BERT? |
|---|---|---|---|---|---|---|---|
| KinyarwandaNews | 0.838 | 0.891 | 0.835 | 0.820 | 0.843 | 0.837 | barely (k=3: +0.005) |
| KirundiNews | 0.879 | 0.906 | 0.858 | 0.810 | 0.794 | 0.807 | no |
| DengueFilipino (real test) | 0.979 | 0.945 | 0.864 | 0.846 | 0.884 | 0.893 | no |
| SwahiliNews | 0.897 | 0.927 | 0.850 | 0.843 | 0.883 | 0.887 | no |
| 20News (Table 3) | 0.868 | 0.685 | 0.607 | 0.562 | 0.607 | 0.604 | no |

So we get the paper's numbers, but the claim that gzip beats BERT does not hold:

- With k=2, the code counts a sample as correct if one of the two neighbours has the right label. This is a top-2 accuracy. With a normal kNN, gzip loses 5 to 8 points and is below (or equal to) BERT with k=1 on all four datasets. We get the same k=1 numbers as Schutte.
- In 2023 the DengueFilipino test set was a copy of the training set. With the real test set, gzip k=1 gets 0.864 against 0.979 for BERT. KirundiNews has a similar problem: 86% of its test samples are also in the training set.
- Many texts are duplicated, so many distances are equal. Just changing the sorting algorithm (stable sort) moves KirundiNews k=1 from 0.858 to 0.892.

### Deviations and challenges

- DengueFilipino: until 2024 the Hugging Face loader used train.csv for the test split too (fixed in commit 59af6924a4). This is why the paper gets ~100%, even though Table 1 says there are 500 test samples. We run both versions: filipino_2023 (test = train) and filipino_2024 (real test set).
- The Filipino data is multi-label. The original loader keeps the first label and drops tweets with no label, so we have 3,181 training and 346 test samples instead of 4K and 500. The paper does not mention it, and it may explain why our k=2 random-tie score (0.925) is different from Schutte's (0.851).
- Environment: the Python 3.7 Docker image is based on Debian 11, which is end-of-life, and apt-get failed. We used snapshot.debian.org frozen at 2023-09-19.
- Dependencies: requirements.txt only pins the direct dependencies. pip installed 2026 versions of the others, and some (e.g. xxhash 3.6.1) do not work with Python 3.7 anymore. We pinned them to 2023 versions in [constraints-2023.txt](constraints-2023.txt).
- Running the container as a normal user makes git refuse to read the repository, so we save the commit at build time.
- 20News does not run on our machine with the original code: the process was killed by the system (out of memory) after 19 seconds, before computing any distance. In `main_text.py` (line 260), `np.array(test_data)[i : i + 100]` turns all the test texts into a numpy array where every row has the size of the longest text. For 20News this is 7,532 texts × 160,616 characters × 4 bytes = 4.8 GB, and it is rebuilt for every block of 100 texts. The other datasets have short texts, so they are not affected. We replaced it with `test_data[i : i + 100]` (same strings, so the same bytes are compressed), only for 20News and on a copy of the code ([results/20News/memory_patch.diff](results/20News/memory_patch.diff)). With this change the run uses about 0.7 GB.
- Ties: the code sorts neighbours with np.argsort, which is not stable, so the order of tied neighbours depends on the implementation. It is deterministic, but it changes the results (KirundiNews: 0.906 to 0.927 with the paper's metric).
- Two small gaps remain (KirundiNews 0.905 vs 0.906, DengueFilipino 0.998 vs 1.000). Schutte has the same ones. They may come from the order of the data, but we did not test it.

### Is the original study reproducible?

The numbers are reproducible, but the conclusion is not supported.

- With the authors' code we get the four gzip results of Table 5 within 0.002, and the 20News result of Table 3 (0.685) exactly. It was not easy: we had to freeze apt, pin about 35 dependencies and rebuild the 2023 version of DengueFilipino. Without that, the environment does not build and the Filipino result drops to 0.945. 20News also needed a one-line memory fix to run on a 7 GB machine.
- The claim "gzip beats BERT on low-resource languages" relies on a top-2 accuracy and on test sets that overlap with the training sets. With a normal kNN, gzip is below or equal to BERT on the four datasets.
- The differences come from the accuracy rule, the dataset version, the data loader and the order of tied neighbours. None of them is random, but the paper does not document them.
- We did not reproduce the baselines (no code, and they were tuned on the test set), the rest of Table 3 and SogouNews (too long, or data not provided), or the few-shot experiments.

## Replication protocol

The replication is designed; a small part of it (a bag-of-words baseline and a cleaned test set) was executed. Each factor comes from something we observed in the paper, in Schutte's analysis, or in our reproduction.

### Variability factors

| Variability factor | Possible values | Why it is worth considering |
|--------------------|-----------------|-----------------------------|
| Scoring rule | top-2 (paper), 1-NN, 3-NN | Appendix C reports the "maximum possible accuracy"; a real kNN lowers gzip by 5 to 8 points in our runs. |
| Tie order | numpy default sort, stable sort, random tie-breaking | Duplicated texts give equal distances (35% of KirundiNews test samples); a stable sort moves KirundiNews 1-NN from 0.858 to 0.892. |
| Test set | as released in 2023, real test set (DengueFilipino), test samples whose text is in train removed | DengueFilipino's test set was a copy of its training set; 86% of KirundiNews test samples have their text in train. |
| Distance | NCD (gzip, bz2, lzma), TF-IDF cosine (bag of words) | Table 5 has no simple lexical kNN baseline; Schutte points to work comparing gzip with bag-of-words. |
| Compressor | gzip, bz2, lzma | Section 6.1 compares compressors only in few-shot on AGNews, DBpedia and SogouNews, not on the low-resource datasets. The README of the released code lists only gzip, lzma and bz2 for --compressor, so zstd (tested in the paper) is left out. |
| Training size | full training set, 5-shot | Table 5 reports 5-shot results (mean of five trials). Appendix C states that k = 2 and the "maximum possible accuracy" apply to all datasets. |
| Subsample | full test set, 1,000 test samples | The paper uses 1,000 test samples in its compressor comparison (Section 6.1) because lzma is slow.|
| Seeds | fixed seeds, unseeded | Random tie-breaking and few-shot sampling are unseeded in the code. |
| Environment | Python 3.7 with 2023 libraries, recent versions | The original environment no longer builds without freezing apt and dependencies. |

**Constraints across factors:** 
- Top-2 and random tie-breaking are incompatible (top-2 never picks one label).
- Random tie-breaking and few-shot sampling require fixed seeds, otherwise results cannot be repeated.
- lzma requires the 1,000-sample subsample (too slow on full data).
- The bag-of-words distance is only evaluated with a real kNN prediction (not top-2).


### Feature model of the replication

UVL file: [replication.uvl](Replication.uvl). Diagram: ![feature model](replication-feature-model.svg). Number of valid configurations: **852**.

### Hypotheses and expected results

| Variation | Hypothesis | Expected result | Deviation indicating fragility | Status |
|---|---|---|---|---|
| Scoring rule: top-2 to 1-NN | The gain over BERT comes from the metric | gzip loses 5 to 8 points and falls below or level with BERT on the four datasets | the sign of the gap to BERT changes on a dataset | observed during the reproduction: confirmed |
| Tie order: default to stable sort | Results depend on sorting when duplicates are frequent | no change on SwahiliNews (2.5% ties), several points on KirundiNews | change over 1 point (random-tie std is 0.2 to 1 point) | observed during the reproduction: KirundiNews +3.4, SwahiliNews +0.1, but KinyarwandaNews -0.3 despite 52% of tied nearest neighbours, so the tie rate alone does not explain the effect |
| Test set: real or cleaned | Test contamination inflates accuracy | DengueFilipino 1.000 to 0.864; lower accuracy on the clean part of KirundiNews and KinyarwandaNews | drop over 5 points | executed: confirmed on DengueFilipino (-13.6) and KinyarwandaNews (gzip -15.3, TF-IDF -14.5); inconclusive on KirundiNews (130 samples) |
| Distance: TF-IDF kNN instead of NCD | gzip's accuracy is not specific to compression | TF-IDF 1-NN within 2 points of gzip 1-NN | TF-IDF beats gzip 1-NN by over 2 points on at least two datasets | executed on three datasets: mixed results, criterion not met |
| Compressor: bz2, lzma | Same ordering as in Section 6.1 (few-shot) | lzma within 1 point of gzip, bz2 below | bz2 above gzip, or lzma over 1 point away | designed only |
| Training size: 5-shot | The few-shot advantage over BERT partly comes from the top-2 rule | with 1-NN scoring, the 5-shot gap to BERT shrinks (Table 5: 0.541 vs 0.386 on KirundiNews) | gzip falls below BERT in 5-shot | designed only |
| Environment: recent versions | Results are deterministic | identical, or within 0.001 | difference over 0.5 point | designed only |


### Replication executed (optional)

We ran the bag-of-words variation (scripts/replicate_bow.py: TF-IDF with cosine similarity, same training and test sets as the reproduction, default scikit-learn settings) on KinyarwandaNews, KirundiNews and SwahiliNews. Results are in results/replication/.

| Dataset | gzip 1-NN | TF-IDF 1-NN | Difference | gzip 3-NN | TF-IDF 3-NN | gzip 5-NN | TF-IDF 5-NN |
|---|---|---|---|---|---|---|---|
| KinyarwandaNews | 0.835 | 0.837 | +0.2 | 0.843 | 0.835 | 0.837 | 0.836 |
| KirundiNews | 0.858 | 0.905 | +4.7 | 0.794 | 0.821 | 0.807 | 0.828 |
| SwahiliNews | 0.850 | 0.819 | -3.1 | 0.883 | 0.841 | 0.887 | 0.844 |

The hypothesis (TF-IDF within 2 points of gzip 1-NN) holds on KinyarwandaNews only. TF-IDF is 4.7 points above gzip on KirundiNews, and 3.1 points below it on SwahiliNews. The fragility criterion (TF-IDF above gzip by more than 2 points on at least two datasets) is therefore not met, and the results are mixed. 

Test set cleaning. We scored TF-IDF (scripts/replicate_bow.py) and gzip (scripts/replicate_dedup.py, from the saved distance matrices) on the test samples whose text does not appear in the training set.

| Dataset | Clean test samples | TF-IDF 1-NN, all test | TF-IDF 1-NN, clean only | gzip 1-NN, all test | gzip 1-NN, clean only |
|---|---|---|---|---|---|
| KirundiNews | 130 / 923 | 0.905 | 0.892 | 0.858 | 0.800 |
| KinyarwandaNews | 2,028 / 4,254 | 0.837 | 0.692 | 0.835 | 0.682 |
| SwahiliNews | 7,304 / 7,338 | 0.819 | 0.818 | 0.850 | not run (99.5% of the test set is already clean) |

On KinyarwandaNews (2,028 clean samples, about ±2 points of uncertainty), both methods lose about 15 points on the clean samples: gzip 1-NN falls from 0.835 to 0.682 (-15.3) and TF-IDF from 0.837 to 0.692 (-14.5), and the two methods stay within 1 point of each other. This confirms the hypothesis that test contamination inflates accuracy (a drop of more than 5 points) for both methods; it is consistent with overlap inflating the scores, although the clean samples are also a different, possibly harder, subset of the test set. We cannot say how BERT would score on these samples, because its code is not available and its 0.838 comes from the full test set. On SwahiliNews nothing changes. On KirundiNews, at k=1, gzip loses 5.8 points and TF-IDF 1.2 points, so the gap between them grows from 4.7 to 9.2 points: this does not support the idea that TF-IDF's advantage comes from the overlap. But with 130 clean samples (a 9-point gap is 12 samples, the uncertainty is about ±6 points, and gzip goes from 0.800 at k=1 to 0.908 at k=5), this result is only indicative.

## Conclusion

**Reproducibility.** The numbers of the paper are reproducible with the authors' code (within 0.002), but only after freezing the system packages and the transitive dependencies at their 2023 versions and rebuilding the 2023 state of DengueFilipino. The conclusion that gzip beats BERT is not supported by the numbers we checked: it rests on a top-2 accuracy and on test sets that overlap with the training sets. With a standard 1-NN prediction, gzip falls below or level with BERT on the four datasets.

**Replication protocol.** We identified nine variability factors, modelled them in UVL (852 valid configurations), and formulated seven hypotheses. Three variations (scoring rule, tie order, real DengueFilipino test set) were observed during the reproduction. We executed two more. A TF-IDF baseline is level with gzip on KinyarwandaNews (+0.2 points), above it on KirundiNews (+4.7) and below it on SwahiliNews (-3.1). On the test samples whose text is not in the training set, gzip 1-NN loses 15.3 points on KinyarwandaNews (0.835 to 0.682), as much as TF-IDF, which supports the hypothesis that test contamination inflates the scores; the KirundiNews result (130 clean samples) is inconclusive.

**Limitations.** The baselines (BERT, mBERT, LSTM) were not reproduced: their numbers come from the paper, were tuned on the test set, and for DengueFilipino may also come from a test set equal to the training set. We covered four datasets of Table 5, not Table 3 or the few-shot experiments. The bag-of-words baseline uses default settings, overlap is measured by exact text match, and the clean subsets are different, possibly harder, subsets of the test sets.

**Next steps.** Compare bz2 and lzma with gzip on KirundiNews, run the few-shot setting with a real 1-NN prediction and fixed seeds, and retrain BERT with a validation set instead of the test set.

## AI usage statement

| Tool and model | Used for | What we checked |
|----------------|----------|-----------------|
| Claude Code (Claude Opus 5.5) | Docker environment, data download, reproduction scripts and GitHub Action | The image builds and gives the same results on a second computer; the original scoring rule gives the paper's numbers; our k=1 results match Schutte's |
