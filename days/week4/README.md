# Weeks 3–4: Classical ML Mastery + Hardware Intelligence
### Days 13–27 | 3–4 hrs/day | Goal: Build the ML toolkit used in real hardware research

---

# WEEK 3 (Days 13–19): XGBoost, Clustering, and Explaining Models

---

## Day 13 — XGBoost: the most powerful classical ML model

**Why this day matters:** XGBoost wins more ML competitions than any other model. For hardware data — which is tabular — it often outperforms neural networks. NVIDIA engineers use it for performance prediction internally.

### Read (1 hr)
- [XGBoost paper](https://arxiv.org/abs/1603.02754) — abstract + section 1 + figure 1 only (15 min)
- [XGBoost docs: Getting Started](https://xgboost.readthedocs.io/en/latest/get_started.html)

### Code (3 hrs)
`day13_xgboost_ipc.ipynb`:

```python
import xgboost as xgb
from sklearn.model_selection import cross_val_score, GridSearchCV

# Regression: predict IPC
xgb_reg = xgb.XGBRegressor(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    early_stopping_rounds=20
)
```

Tasks:
1. Train XGBoost regression (IPC prediction) — beat your random forest R²
2. Plot training vs validation loss curves — identify if you're overfitting
3. Tune 3 hyperparameters using `GridSearchCV`: `max_depth`, `learning_rate`, `n_estimators`
4. Use `xgb.plot_importance()` to see feature importances
5. Compare all models so far in a clean table: LinearReg | RandomForest | XGBoost | R² | MAE | RMSE

---

## Day 14 — LightGBM + hyperparameter tuning discipline

**Why this day matters:** LightGBM is faster than XGBoost for large datasets. At Apple and NVIDIA, inference data comes in at millions of samples — speed matters.

### Read (30 min)
- [LightGBM docs: Quick Start](https://lightgbm.readthedocs.io/en/latest/Quick-Start.html)
- Understand the core difference: LightGBM uses leaf-wise growth; XGBoost uses level-wise.

### Code (3 hrs)
`day14_lightgbm_tuning.ipynb`:
1. Train LightGBM on the same IPC prediction task
2. Use `optuna` for hyperparameter search (install: `pip install optuna`):
   ```python
   import optuna
   def objective(trial):
       params = {
           'num_leaves': trial.suggest_int('num_leaves', 20, 300),
           'learning_rate': trial.suggest_float('learning_rate', 1e-4, 0.3, log=True),
           'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
       }
       # return negative cv score (optuna minimizes)
   study = optuna.create_study(direction='minimize')
   study.optimize(objective, n_trials=50)
   ```
3. Plot: Optuna optimization history — does it converge?
4. Final comparison table: all models including optimized LightGBM

---

## Day 15 — SHAP values: explaining ML predictions for hardware

**Why this day matters:** At Apple's hardware interview, they won't just ask "what did your model predict?" They'll ask "WHY did it predict that?" SHAP gives you that answer.

### Read (45 min)
- [SHAP docs: Getting Started](https://shap.readthedocs.io/en/latest/example_notebooks/overviews/An%20introduction%20to%20explainable%20AI%20with%20Shapley%20values.html)
- Understand: global importance (mean |SHAP|) vs local importance (SHAP for one sample)

### Code (3 hrs)
`day15_shap_analysis.ipynb`:

```python
import shap
explainer = shap.TreeExplainer(xgb_model)
shap_values = explainer(X_test)
```

Tasks:
1. **Global:** `shap.summary_plot()` — which features drive IPC predictions across all benchmarks?
2. **Local:** Pick the benchmark with the highest IPC. Use `shap.waterfall_plot()` to explain *this specific prediction*
3. **Local:** Pick the benchmark with the lowest IPC. Same thing.
4. **Interaction:** `shap.dependence_plot('l1_miss_rate', shap_values, X_test)` — how does L1 miss rate interact with bandwidth?
5. **Write:** For each of the top 3 global features, write an architectural explanation of why its SHAP pattern makes sense.

### This matters for your capstone
Your capstone report needs a SHAP analysis section. The ability to say "My model predicted low cache hit rate for this benchmark *because* it has high reuse distance AND irregular access patterns, as shown by SHAP" is what separates a student project from research-quality work.

---

## Day 16 — K-means clustering: grouping workloads automatically

**Why this day matters:** Hardware engineers cluster workloads to design cache hierarchies, prefetchers, and branch predictors that work well for "typical" programs. ML does this automatically.

### Read (30 min)
- Pytopia ML repo → `10_Clustering/` → K-Means section

### Code (3 hrs)
`day16_workload_clustering.ipynb`:
1. K-means with k=2,3,4,5 — compute silhouette score for each
2. Plot: silhouette scores vs k (elbow method)
3. For optimal k, plot clusters in 2D using PCA
4. Label each cluster with its dominant characteristics:
   - What's the mean L1 miss rate in this cluster?
   - What's the mean IPC?
   - What workload types tend to fall here?
5. **Hardware insight:** Name each cluster — e.g., "High-IPC compute-bound", "Memory-thrashing", "Balanced"

---

## Day 17 — PCA and t-SNE: visualizing hardware data in 2D

**Why this day matters:** 20-dimensional hardware counter space is impossible to visualize. PCA reduces it to 2D while preserving variance. This is standard in hardware ML papers.

### Code (3 hrs)
`day17_dimensionality_reduction.ipynb`:

```python
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
print(f"Explained variance: {pca.explained_variance_ratio_.sum():.2%}")

# t-SNE (for non-linear structure)
tsne = TSNE(n_components=2, perplexity=30, random_state=42)
X_tsne = tsne.fit_transform(X_scaled)
```

Tasks:
1. PCA: scatter plot colored by workload type — do memory-bound and compute-bound separate?
2. PCA: plot the component loadings — what does PC1 actually represent in hardware terms?
3. t-SNE: same scatter plot — does t-SNE reveal structure PCA misses?
4. **Side-by-side comparison:** PCA vs t-SNE for your hardware dataset
5. Write: "PC1 seems to represent [X] because the counters with highest loading are [Y] and [Z]"

---

## Day 18 — Assignment 3: Full classical ML pipeline

### Assignment 3: The Performance Analyst Report
**Due:** End of Day 18 | **Push to GitHub** | **Estimated time:** 4–5 hrs

**Task:** Pretend you're a performance analyst at Intel who needs to explain to a chip architect which workloads stress the L2 cache the most — and build an ML system to predict this automatically.

**Deliverable:** `assignment3_performance_analyst.ipynb`

**Required sections:**

1. **Workload Profiling** — cluster your benchmarks into 3 groups using k-means. Name each cluster based on its hardware counter profile. Include PCA plot.

2. **IPC Predictor** — train and tune an XGBoost model. Beat R² > 0.85 on test set. Report full metrics.

3. **SHAP Explanation** — for the 3 most architecturally interesting benchmarks (high IPC, low IPC, and one anomalous one), provide waterfall plots with written hardware explanations.

4. **Feature Engineering** — create 3 new features that combine existing counters and test if they improve the model. Examples:
   - `memory_pressure = l1_miss_rate * mem_bandwidth`
   - `branch_efficiency = 1 - branch_mispred_rate`
   - `cache_efficiency = l1_hits / (l1_hits + l1_misses)`

5. **Executive Summary** — one page, plain English: "Here's what we learned about which workloads are hardest on the memory system, and why."

---

## Day 19 — Anomaly detection: finding weird hardware behavior

**Why this day matters:** Thermal throttling, hardware bugs, and measurement noise create outlier samples. A model trained on these will fail silently. This is a real problem NVIDIA engineers deal with.

### Code (3 hrs)
`day19_anomaly_detection.ipynb`:

```python
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM

# Isolation Forest — finds outliers by isolating points with short path lengths
iso = IsolationForest(contamination=0.05, random_state=42)
labels = iso.fit_predict(X_scaled)
# -1 = anomaly, 1 = normal
```

Tasks:
1. Run Isolation Forest on your hardware dataset — how many anomalies found?
2. Visualize anomalies in PCA space — where do they sit?
3. Inspect the anomalous benchmarks — what's unusual about their counter values?
4. **Simulate** a thermal throttling event: take one benchmark, multiply IPC by 0.3 and increase memory latency by 3x. Does Isolation Forest catch it?
5. Retrain your XGBoost with anomalies removed — does performance improve?

---

# WEEK 4 (Days 20–27): Neural Networks Foundation

---

## Day 20 — Karpathy micrograd: backpropagation from scratch

**Why this day matters:** This is the most important conceptual day in the entire 50-day plan. If you understand micrograd, you understand how every neural network — including the ones running on Apple Neural Engine and NVIDIA GPUs — learns.

### Read/Watch (2 hrs)
- [Karpathy micrograd video](https://youtu.be/VMj-3S1tku0) — watch the full thing (2h 25min). This is not optional.
- Read the [micrograd source code](https://github.com/karpathy/micrograd/blob/master/micrograd/engine.py) — it's only 100 lines

### Code (2 hrs)
`day20_micrograd.ipynb`:
1. Clone micrograd: `git clone https://github.com/karpathy/micrograd`
2. Run all examples in the README
3. **Extend it:** Add a `tanh` activation and verify its gradient manually
4. Train a tiny 2-layer MLP on your hardware classification task (memory-bound vs compute-bound) using only micrograd — no sklearn, no PyTorch
5. Verify: does it reach >70% accuracy?

### Mentor check-in — most important this week
*"Without using the word 'gradient', explain why the chain rule is necessary for training a neural network."*

---

## Day 21 — PyTorch basics: tensors and autograd

**Why this day matters:** PyTorch is the standard framework at Apple, NVIDIA, Google, and Meta. Every ML role you apply for will ask about it.

### Read (1 hr)
- [PyTorch 60-minute blitz](https://pytorch.org/tutorials/beginner/deep_learning_60min_blitz.html) — complete it

### Code (2.5 hrs)
`day21_pytorch_intro.ipynb`:
```python
import torch
import torch.nn as nn

# Everything in PyTorch is a tensor
x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
y = x ** 2 + 3 * x
z = y.sum()
z.backward()
print(x.grad)  # should be 2*x + 3

# Build a tiny model
model = nn.Sequential(
    nn.Linear(8, 16),
    nn.ReLU(),
    nn.Linear(16, 1)
)
```

Tasks:
1. Verify autograd manually — compute gradient by hand, confirm PyTorch agrees
2. Build a 3-layer MLP for IPC regression using `nn.Sequential`
3. Write a training loop (the same pattern you'll use for every model ever):
   ```python
   for epoch in range(num_epochs):
       optimizer.zero_grad()
       pred = model(X_batch)
       loss = criterion(pred, y_batch)
       loss.backward()
       optimizer.step()
   ```
4. Plot training loss curve
5. **Compare to XGBoost** — does the MLP match XGBoost's R² on hardware data?

---

## Day 22 — PyTorch DataLoaders: handling real data

### Code (3 hrs)
`day22_dataloaders.ipynb`:

```python
from torch.utils.data import Dataset, DataLoader

class HardwareCounterDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

dataset = HardwareCounterDataset(X_train, y_train)
loader = DataLoader(dataset, batch_size=32, shuffle=True)
```

Tasks:
1. Build proper Dataset and DataLoader for your hardware data
2. Add data augmentation: add Gaussian noise to counter values (simulates measurement noise)
3. Train your MLP with proper batched training
4. Implement early stopping: stop if validation loss doesn't improve for 10 epochs
5. Save/load model weights: `torch.save(model.state_dict(), 'ipc_predictor.pt')`

---

## Day 23 — Deeper MLPs: architecture choices matter

### Code (3 hrs)
`day23_mlp_architecture.ipynb`:

Experiment with 4 MLP architectures on your hardware regression task:
1. Narrow deep: [8 → 16 → 16 → 16 → 1]
2. Wide shallow: [8 → 128 → 1]  
3. Bottleneck: [8 → 64 → 8 → 64 → 1]
4. ResNet-style: [8 → 32 → 32 → 1] with skip connection

For each:
- Plot training + validation loss
- Report test R² and MAE
- Note: how long did it take to train?

**Key question in markdown:** "For small tabular datasets like hardware counters (N < 10,000), why do deep MLPs often underperform gradient boosting?"

---

## Day 24 — Batch normalization, dropout, and regularization

### Code (3 hrs)
`day24_regularization.ipynb`:

```python
model = nn.Sequential(
    nn.Linear(8, 64),
    nn.BatchNorm1d(64),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(64, 32),
    nn.BatchNorm1d(32),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(32, 1)
)
```

Tasks:
1. Train with/without BatchNorm — compare loss curves
2. Train with dropout=0, 0.2, 0.5 — find the sweet spot
3. Train with L2 regularization (weight decay): `optimizer = torch.optim.Adam(model.parameters(), weight_decay=1e-4)`
4. Plot: validation loss for all variants — which generalizes best?

---

## Day 25 — Assignment 4: MLP vs XGBoost showdown

### Assignment 4: Neural Network vs Gradient Boosting
**Due:** End of Day 25 | **Push to GitHub**

**Task:** Which model should a performance engineer deploy to predict IPC in a production monitoring system?

**Deliverable:** `assignment4_nn_vs_xgboost.ipynb`

**Required sections:**
1. **Model comparison table** — R², MAE, RMSE, training time, inference time for: Linear Reg | Random Forest | XGBoost | MLP | Regularized MLP
2. **Inference latency** — use `time.perf_counter()` to measure how long each model takes to predict 1000 samples. This matters for production.
3. **Training data size sensitivity** — train each model on 10%, 25%, 50%, 75%, 100% of training data. Plot test R² vs training size. Which model needs more data?
4. **Recommendation** — write a clear 1-paragraph engineering recommendation: "For this use case, I recommend X because..."

**Honest answer here:** For hardware counter data (small, tabular, N < 10K), XGBoost usually wins. Recognizing when NOT to use neural networks is a sign of engineering maturity.

---

## Days 26–27 — LSTMs: sequence modeling for memory traces

### Day 26: LSTM theory and implementation

**Why this day matters:** Memory access patterns are *sequences* — the address you access next depends on what you accessed before. LSTMs model sequential dependencies, which is why they work for cache prediction.

### Read (1 hr)
- [Illustrated LSTM](https://colah.github.io/posts/2015-08-Understanding-LSTMs/) — the clearest LSTM explanation ever written. Read fully.

### Code (2.5 hrs)
`day26_lstm_intro.ipynb`:
```python
class CachePredictor(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_size, 1)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        # x shape: (batch, sequence_length, input_size)
        lstm_out, (h_n, c_n) = self.lstm(x)
        out = self.fc(lstm_out[:, -1, :])  # use last timestep
        return self.sigmoid(out)
```

Tasks:
1. Generate a synthetic memory access sequence (alternating stride + random)
2. Build the LSTM cache hit predictor above
3. Train on sequence length=16 (last 16 addresses → predict next hit/miss)
4. Achieve > 65% accuracy on the synthetic sequence

### Day 27 — Sequence data preparation from Champsim

**Why this day matters:** Day 27 is bridge day — you're switching from synthetic data to real memory traces. This is what the capstone needs.

### Install Champsim (if not done)
```bash
git clone https://github.com/ChampSim/ChampSim
cd ChampSim
cmake -B build
cmake --build build
```

### Code (3 hrs)
`day27_champsim_traces.ipynb`:
1. If you have Champsim traces: parse the memory access log format
2. If not: use the synthetic trace generator in `resources/synthetic_trace_generator.py`
3. Build the sequence dataset:
   - Each sample: last 16 memory addresses + PC values (features)
   - Label: was the next access a cache hit? (1) or miss? (0)
4. Verify class balance — what % of accesses are hits vs misses?
5. Split into train/val/test (70/15/15) maintaining temporal order (no shuffle — time matters for sequences)

---

*End of Week 4. You now have the full ML toolkit. Next week: neural network depth + capstone prep.*
