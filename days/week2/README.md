# Week 2: Stats, Architecture Framing + First Real ML Models
### Days 8–12 | 3–4 hrs/day | Goal: Build intuition for hardware data + first ML results

---

## Day 8 — Probability and distributions in hardware performance

**Why this day matters:** Hardware counter values are not magic numbers — they follow distributions. Understanding this lets you reason about model uncertainty, which is what Apple ML engineers do when predicting on-device performance.

### Read (1 hr)
- Pytopia ML repo → `05_Statistics/` → chapters 1–2
- Focus: normal distribution, log-normal distribution (IPC often follows this), central limit theorem
- Key insight: **L1 miss rates are often bimodal** — some benchmarks cluster near 0 (cache-friendly) and some near 0.2 (cache-thrashing). A single Gaussian doesn't describe this.

### Code (2.5 hrs)
Complete `day08_distributions.ipynb`:
1. Plot histogram of IPC values — which distribution fits?
2. Fit both normal and log-normal: `scipy.stats.norm.fit()` and `scipy.stats.lognorm.fit()`
3. Overlay fitted distributions on histogram
4. Q-Q plot: `scipy.stats.probplot()` — does IPC look normally distributed?
5. Test if L1 miss rate is bimodal: try fitting a Gaussian Mixture Model with k=2
6. **Hardware insight question to answer in a markdown cell:** "Why might IPC follow a log-normal rather than normal distribution?"

### Mentor check-in
*"If I told you a new benchmark had IPC = 3.5, and our training data had IPC mean = 1.5 and std = 0.4 — would you trust a model's prediction for this benchmark? Why not?"*

---

## Day 9 — Correlation, causation, and hardware counters

**Why this day matters:** Choosing which hardware counters to use as ML features is a design decision. Wrong choices give you a model that works on one microarchitecture and fails on another.

### Read (45 min)
- Skim: [Performance Counter Selection for ML](https://ieeexplore.ieee.org/document/9499857) — abstract + section 1 + figures only
- This is an actual IEEE paper on using ML with hardware counters. You will cite papers like this in your capstone report.

### Code (3 hrs)
Complete `day09_feature_selection.ipynb`:
1. Compute full correlation matrix (Pearson)
2. Compute Spearman correlation (for non-linear relationships)
3. **Variance Inflation Factor (VIF):** detect multicollinearity between counters
   ```python
   from statsmodels.stats.outliers_influence import variance_inflation_factor
   ```
4. Use `SelectKBest` from sklearn to find the top 4 features for predicting IPC
5. Plot: feature importance from SelectKBest vs correlation magnitude — do they agree?
6. Write 3 markdown cells answering:
   - Which counter is most predictive of IPC? Why architecturally?
   - Which two counters are most collinear? What does that mean?
   - If you could only use 3 counters, which would you pick?

### The insight to internalize
Feature selection in hardware ML is different from image ML. Every counter you include has a measurement cost (PMU can only track N counters simultaneously). A model using 20 counters is useless in production. Always think: "Would this work in a real deployment?"

---

## Day 10 — Architecture framing: building the mental map

**Why this day matters:** This is the day that separates ECE ML engineers from CS ML engineers. You already understand this hardware — now map every ML concept to it.

### Read (1.5 hrs)
These are short reads — no more than 20 min each:
1. [Understanding Cache Replacement Policies](https://dl.acm.org/doi/10.1145/1815961.1815971) — skim figures and intro
2. [Hawkeye Cache Replacement paper](https://www.cs.utexas.edu/users/lin/papers/isca16.pdf) — pages 1–3 only (this is your capstone's reference paper)
3. Review your ECE memory hierarchy notes — specifically: what happens on an LLC miss? What's the reuse distance?

### Concept mapping exercise (1.5 hrs)
Open `day10_arch_mapping.md` and fill in this table for every ML concept learned so far:

| ML Concept | Hardware Equivalent | Why It Matters for Your Capstone |
|------------|--------------------|---------------------------------|
| Training data sample | Single memory access with its reuse distance | ... |
| Feature vector | PMU counters at time of cache access | ... |
| Label (y) | Cache hit (1) or miss (0) for this access | ... |
| Model overfitting | Predictor that works on training benchmark but fails on new code | ... |
| Hyperparameter | Cache associativity / number of ways | ... |
| Inference latency | Prediction overhead added to every cache lookup | ... |

This table goes in your capstone report introduction. It shows an interviewer that you understand *both* sides.

### Mentor check-in
*"Explain to me what 'reuse distance' means and why it's the most important feature for predicting cache behavior."*

---

## Day 11 — Random forests: the best classical ML model for hardware data

**Why this day matters:** Random forests work extremely well on tabular hardware counter data. They're also interpretable — you can ask "which counter mattered most?" This is what CPU architects use in practice.

### Read (45 min)
- Pytopia ML repo → `08_Ensemble/` → Random Forest section
- [scikit-learn Random Forest docs](https://scikit-learn.org/stable/modules/ensemble.html#forests-of-randomized-trees) — the first 2 sections

### Code (3 hrs)
Complete `day11_random_forest.ipynb`:

**Part 1: Regression (predicting IPC)**
```python
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score

rf = RandomForestRegressor(n_estimators=100, random_state=42)
scores = cross_val_score(rf, X, y, cv=5, scoring='r2')
print(f"R² = {scores.mean():.3f} ± {scores.std():.3f}")
```
Beat your Day 6 linear regression baseline.

**Part 2: Classification (memory-bound vs compute-bound)**
```python
from sklearn.ensemble import RandomForestClassifier

# Create binary labels: 1 = memory-bound (L1 miss rate > 0.05), 0 = compute-bound
y_class = (df['l1_miss_rate'] > 0.05).astype(int)
```
Report: accuracy, precision, recall, F1, confusion matrix

**Part 3: Feature importances**
```python
importances = rf.feature_importances_
# Plot as horizontal bar chart, sorted by importance
```

**Write in a markdown cell:** "The top 3 most important features are X, Y, Z. This makes sense architecturally because..."

### Mentor check-in
*"Why does a random forest outperform a single decision tree? What does 'random' mean in random forest?"*

---

## Day 12 — Assignment 2: Hardware workload classifier

**Submission day.** Build, document, submit.

### Assignment 2: Workload Classifier
**Due:** End of Day 12 | **Estimated time:** 4 hrs | **Push to GitHub**

**Task:** Build the best random forest classifier you can to label benchmarks as memory-bound or compute-bound. Report your results honestly.

**Deliverable:** `assignment2_workload_classifier.ipynb` containing:

1. **Data section**
   - Dataset description (how many samples, which features, class balance)
   - Feature distributions — are any skewed? Did you normalize?
   - Class balance — are memory-bound and compute-bound equally represented?

2. **Model section**
   - Random forest with `GridSearchCV` to tune: `n_estimators`, `max_depth`, `min_samples_split`
   - 5-fold cross-validation — report mean ± std for F1 score
   - Final test set evaluation: confusion matrix + classification report

3. **Interpretation section**
   - Feature importance bar chart (top 8 features)
   - **Most important part:** For each of your top 3 features, write 2 sentences explaining *why* it's predictive from an architecture perspective. Don't just say "it has high importance" — say what's happening in the microarchitecture.

4. **Failure analysis**
   - Show 3 benchmarks your model misclassified
   - Hypothesize why — is it a noisy benchmark? A microarchitecture quirk?

**Grading rubric (for mentor):**
- Model beats majority-class baseline (just predicting the most common class): 20%
- Cross-validation done correctly (no data leakage): 20%
- Feature importance analysis shows architectural understanding: 30%
- Failure analysis shows engineering maturity: 30%

---

## Week 2 Key Concepts Summary

By the end of week 2 you should be able to answer:
- [ ] What distribution does IPC typically follow and why?
- [ ] How do you select features for hardware counter ML models?
- [ ] What's the difference between Pearson and Spearman correlation?
- [ ] How does a random forest work at a high level?
- [ ] What does feature importance tell you — and what doesn't it tell you?
- [ ] Why is cross-validation critical (vs. simple train/test split)?

---

*Next week: XGBoost, SHAP values, and clustering — the tools that real ML-for-hardware papers use.*
