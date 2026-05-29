# Week 1: Python Foundations + Hardware Data Intuition
### Days 1–7 | 3–4 hrs/day | Goal: Be fluent in the tools ML engineers use daily

---

## Day 1 — Python review: the parts that matter for ML

**Why this day matters:** ML code is 90% Python. You need to be fast with functions, classes, and list comprehensions before you can read research code.

### Read (1 hr)
- Pytopia ML repo → `01_Python/` → chapters 1–3 (functions, classes, comprehensions)
- Focus on: lambda functions, *args/**kwargs, class inheritance — these appear constantly in PyTorch

### Code (2 hrs)
Open `day01_python_warmup.py` in this folder and complete all 10 exercises. They cover:
1. Writing a `DataLoader` class with `__iter__` and `__len__`
2. Using list comprehensions to filter hardware counter data
3. Writing decorators (used everywhere in PyTorch)
4. File I/O — reading a CSV of benchmark results

### Submit
Push completed `day01_python_warmup.py` to your personal repo. Every day has a commit — no exceptions. Commit messages should be descriptive: `Day 1: completed Python warmup, struggled with decorators`.

### Mentor check-in question
*"Walk me through how Python's `__iter__` works and where you'd use it in an ML training loop."*

---

## Day 2 — NumPy: the language of ML

**Why this day matters:** Every ML framework (PyTorch, TensorFlow) is built on NumPy semantics. If you understand broadcasting and vectorization, you understand how tensor operations work — which is what interviewers at NVIDIA test.

### Read (45 min)
- Pytopia ML repo → `02_NumPy/` → chapters 1–4
- **Key concepts to understand deeply:** broadcasting rules, axis operations, fancy indexing, `np.einsum`

### Code (2.5 hrs)
Complete `day02_numpy_hardware.ipynb`. Tasks:
1. Create a (1000, 8) array representing 1000 benchmark samples with 8 hardware counters each
2. Compute mean, std, min, max per counter using axis operations (no loops)
3. Normalize the array using broadcasting: `(X - X.mean(axis=0)) / X.std(axis=0)`
4. Implement matrix multiplication manually with `np.dot` and verify with `@` operator
5. **Bonus:** Implement a naive attention score: `softmax(Q @ K.T / sqrt(d_k))` — this is the core of transformer attention

### Concept to internalize
Matrix multiplication is the heart of neural network forward passes. When NVIDIA talks about GEMM (General Matrix Multiply) optimization, this is what they mean. Keep that in mind.

### Mentor check-in question
*"What happens when you multiply a (1000, 8) array by a (8,) array in NumPy? Draw it out."*

---

## Day 3 — Pandas: reading and exploring hardware trace data

**Why this day matters:** Real hardware performance data comes in CSVs and tables — PMU counter exports, Champsim output, SPEC results. You need to navigate DataFrames fluently.

### Read (30 min)
- Pytopia ML repo → `03_Pandas/` → chapters 1–3 (DataFrames, indexing, groupby)

### Get the data (30 min)
Download the SPEC CPU2017 results CSV from Kaggle:
- Search Kaggle datasets: "SPEC CPU2017 benchmark results"
- Or use the synthetic hardware dataset in `resources/synthetic_hw_traces.csv` (provided in this repo)

### Code (2.5 hrs)
Complete `day03_hardware_eda.ipynb`. Tasks:
1. Load the hardware counter CSV into a DataFrame
2. Check for missing values: `df.isnull().sum()`
3. Compute per-benchmark statistics: `df.groupby('benchmark')['IPC'].describe()`
4. Filter: find all benchmarks where L1 miss rate > 0.05
5. Sort by IPC, show top 10 and bottom 10
6. Export cleaned DataFrame to `cleaned_traces.csv`

### Key insight
When you look at hardware trace data, always ask: "Which counters are correlated? Which benchmarks cluster together? What would make a good ML feature?" You're building the intuition you need for the capstone.

### Mentor check-in question
*"What's the difference between `groupby().mean()` and `groupby().agg()`? When would you use each?"*

---

## Day 4 — Matplotlib + Seaborn: making hardware data visible

**Why this day matters:** Every paper you read at Apple or NVIDIA has roofline plots, performance charts, and heatmaps. You need to make these fluently — and your capstone report needs them.

### Read (20 min)
- Pytopia ML repo → `04_Visualization/` → chapters 1–2
- Skim: [matplotlib cheatsheet](https://matplotlib.org/cheatsheets/)

### Code (3 hrs)
Complete `day04_hardware_viz.ipynb`. Build these 6 plots using the hardware trace data:
1. **Bar chart:** IPC comparison across 10 benchmarks (sorted, with error bars for std)
2. **Scatter plot:** L1 miss rate vs IPC — do you see a trend?
3. **Heatmap:** Correlation matrix of all 8 hardware counters using Seaborn
4. **Box plot:** Distribution of branch misprediction rate per workload type
5. **Line plot:** IPC over time for a streaming benchmark (simulate with synthetic data)
6. **Roofline-style plot:** Arithmetic intensity vs performance (this one matters — NVIDIA uses these)

### Save all plots
Save each as a `.png` in `day04_plots/`. You'll reuse some in your capstone report.

### Mentor check-in question
*"Looking at your correlation heatmap — which two counters are most correlated? What does that mean architecturally?"*

---

## Day 5 — Statistics: the math behind every ML decision

**Why this day matters:** When you say "my model improved performance by 3%", an interviewer at Apple will ask: "Is that statistically significant?" You need to know.

### Read (1 hr)
- Khan Academy Statistics: Probability distributions, mean/variance (30 min — just the summaries, you know most of this)
- Read: [Why statistical significance matters in ML benchmarking](https://arxiv.org/abs/1803.07925) — skim the abstract and introduction only

### Code (2 hrs)
Complete `day05_stats_hw.ipynb`. Tasks:
1. Fit a normal distribution to IPC values: `scipy.stats.norm.fit(df['IPC'])`
2. Test if two workload classes have significantly different IPC: `scipy.stats.ttest_ind()`
3. Compute Pearson and Spearman correlation between L1 miss rate and IPC
4. Bootstrap confidence intervals for mean IPC (sample 1000 times with replacement)
5. Plot: histogram of IPC values with fitted distribution overlay

### Concept to internalize
Statistical testing tells you if an improvement is real or noise. This is critical when you benchmark your cache predictor in the capstone — you'll need to show the improvement is statistically significant, not just a lucky run.

---

## Day 6 — Scikit-learn intro: ML in 30 lines

**Why this day matters:** Sklearn is the standard ML library for classical models. You'll use it for baselines throughout the plan and in interviews.

### Read (45 min)
- Sklearn docs → [Getting Started guide](https://scikit-learn.org/stable/getting_started.html) — read fully
- Focus on: the `fit/predict/score` API pattern — every sklearn model works the same way

### Code (2.5 hrs)
Complete `day06_sklearn_first_model.ipynb`. Build your first ML model:
1. Load the hardware trace CSV
2. Define features X = [L1_miss_rate, branch_mispred, mem_bandwidth, fp_ops] and target y = IPC
3. Split: `X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)`
4. Train: `LinearRegression().fit(X_train, y_train)`
5. Evaluate: compute R², MAE, RMSE on test set
6. **Baseline to beat:** what's the R² if you just predict the mean IPC for everything?
7. Print a clear results table showing baseline vs your model

### First real result
You just predicted IPC from hardware counters with a machine learning model. This is literally what performance engineers at Intel, Apple, and NVIDIA do for a living.

---

## Day 7 — Assignment 1: Full hardware EDA report

**This is a submission day — no new reading. Just build.**

### Assignment 1: Hardware Performance EDA Report
**Due:** End of Day 7 | **Submit:** Push to your GitHub + share link with mentor

**What to build:**
Create a Jupyter notebook `assignment1_hardware_eda.ipynb` that tells the story of your hardware trace dataset. It must contain:

1. **Dataset overview** — how many benchmarks, what counters, any missing data?
2. **Correlation analysis** — heatmap + top 3 most correlated counter pairs with architectural explanation
3. **Workload classification** — manually label benchmarks as "memory-bound" or "compute-bound" based on L1 miss rate threshold. How many fall in each category?
4. **IPC predictor baseline** — linear regression from Day 6, with proper train/test split and metrics table
5. **3 insights** — write 3 sentences each: what did you learn about this dataset that an ML model should know?
6. **1 visualization** that you think is the most informative — explain why in 2 sentences

**Grading rubric (for mentor):**
- Code runs clean with no errors: 30%
- Visualizations are properly labeled (axes, titles, units): 20%
- The 3 insights show architectural thinking, not just "counter X is high": 30%
- Commit history shows daily work, not one giant commit: 20%

---

## Week 1 Resources Quick Reference

| Topic | Resource | Time |
|-------|----------|------|
| Python OOP | Pytopia ch 1–3 | 2 hrs |
| NumPy broadcasting | Pytopia ch 1–4 | 2.5 hrs |
| Pandas DataFrames | Pytopia ch 1–3 | 1.5 hrs |
| Matplotlib/Seaborn | Pytopia ch 1–2 | 1 hr |
| Scipy stats | Docs + examples | 1 hr |
| Sklearn API | Getting started guide | 45 min |

---

*Next week: Classical ML on real hardware data — random forests, XGBoost, and the question every performance engineer asks: "Which features matter most?"*
