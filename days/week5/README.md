# Weeks 5–7: Deep Learning + Capstone Build
### Days 28–50 | 4–5 hrs/day | Goal: Build, document, and ship Project 1

---

# WEEK 5 (Days 28–34): Neural Network Depth + PyTorch Mastery

---

## Day 28 — Karpathy makemore Part 1: character-level language model

**Why this day matters:** The Karpathy makemore series teaches you to build a real neural network the way practitioners do — not by calling `model.fit()`, but by understanding every tensor operation. Sequence prediction for characters is structurally identical to sequence prediction for memory addresses.

### Watch + Code (4 hrs)
- [makemore Part 1](https://www.youtube.com/watch?v=PaCmpygFfXo) — watch AND code along simultaneously
- Build the bigram model from scratch — don't just copy-paste
- Then build the MLP version

### Connection to make explicit
In a markdown cell, write: "The character → next character prediction here is structurally the same as [memory address at time t] → [cache hit/miss at time t+1] in our capstone. The only difference is..."

---

## Day 29 — Karpathy makemore Part 2: MLP + batch normalization

### Watch + Code (4 hrs)
- [makemore Part 2](https://www.youtube.com/watch?v=TCH_1BHY58I)
- Implement batch normalization from scratch (before using `nn.BatchNorm1d`)
- Understand the "dead neuron" problem — this will matter for your LSTM training

---

## Day 30 — Karpathy makemore Part 3: activations and initialization

### Watch + Code (3.5 hrs)
- [makemore Part 3](https://www.youtube.com/watch?v=P6sfmUTpUmc)
- Key concepts: Kaiming initialization, saturated activations, gradient flow diagnostics
- **Implement:** Plot activation distributions across layers during training — do any layers saturate?

### Hardware connection
NVIDIA Nsight Compute shows you similar per-layer utilization metrics for GPU kernels. When you see a GPU kernel at 2% occupancy, it's like a saturated neuron — it's not contributing. Same diagnostic thinking.

---

## Day 31 — Karpathy makemore Part 4: WaveNet-style architecture

### Watch + Code (4 hrs)
- [makemore Part 4](https://www.youtube.com/watch?v=t3YJ5hKiMQ0)
- Hierarchical sequence processing — how do you model long-range dependencies?
- This is the bridge to the LSTM architecture in your capstone

---

## Day 32 — Transformers: the architecture Apple uses on-device

**Why this day matters:** Apple's Neural Engine runs transformer-based models for Siri, autocorrect, and health sensing. Understanding attention is required for Apple AIML roles.

### Read (2 hrs)
- [Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) — the best visual explanation. Read carefully.
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — abstract + section 3 only (the architecture section)

### Code (2 hrs)
`day32_attention_from_scratch.ipynb`:
```python
import torch
import torch.nn.functional as F
import math

def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Q: (batch, heads, seq_len, d_k)
    K: (batch, heads, seq_len, d_k)
    V: (batch, heads, seq_len, d_v)
    """
    d_k = Q.size(-1)
    # TODO: implement this
    # scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)
    # if mask is not None: apply mask
    # weights = F.softmax(scores, dim=-1)
    # return weights @ V, weights
    pass
```

Tasks:
1. Implement scaled dot-product attention from scratch
2. Verify: for a sequence of length 4, the attention matrix should be 4x4
3. Visualize the attention weights — which tokens attend to which?
4. Apply to your memory access sequence: which past addresses does the model attend to when predicting the next cache event?

---

## Day 33 — GPU memory model: how PyTorch uses the GPU

**Why this day matters:** This is where your ECE background gives you a massive advantage. You understand memory hierarchies — now map them to GPU architecture.

### Read (1.5 hrs)
- [PyTorch Under the Hood](https://pytorch.org/blog/understanding-gpu-memory-1/) — read fully
- [NVIDIA GPU Memory Architecture](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#memory-hierarchy) — just the memory hierarchy section

### Code/Analysis (2 hrs)
`day33_gpu_memory_analysis.ipynb`:
```python
import torch

# Check GPU memory usage
print(torch.cuda.memory_allocated() / 1e6, "MB allocated")
print(torch.cuda.memory_reserved() / 1e6, "MB reserved")

# Memory profiler
with torch.profiler.profile(
    activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
    record_shapes=True,
    with_stack=True
) as prof:
    output = model(input_tensor)
    loss = criterion(output, target)
    loss.backward()

print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))
```

Tasks:
1. Profile your LSTM model on Kaggle's free GPU
2. Identify the top 3 most expensive operations
3. **Fill in this table** from your profiling results:

| Operation | Time (ms) | % of Total | Memory (MB) |
|-----------|-----------|------------|-------------|
| LSTM forward | ? | ? | ? |
| Linear forward | ? | ? | ? |
| Backward pass | ? | ? | ? |

4. Write: "The most expensive operation is [X]. This makes sense because [ECE-level explanation of why]."

---

## Day 34 — Assignment 5: LSTM cache hit predictor v1

### Assignment 5: First LSTM Cache Predictor
**Due:** End of Day 34 | **Push to GitHub**

**Task:** Build a working LSTM that predicts cache hit/miss from a sequence of memory addresses. This is the core model for your capstone.

**Deliverable:** `assignment5_lstm_cache_predictor.ipynb`

**Requirements:**
1. Dataset: Champsim traces or synthetic sequences (documented which)
2. Model: LSTM with at least 2 layers, proper dropout
3. Baseline to beat: "always predict hit" (what accuracy does that give?)
4. Target: >70% accuracy on held-out test sequences
5. Training plot: loss + accuracy for train and validation
6. Error analysis: when does the model fail? Show 5 examples of wrong predictions and hypothesize why
7. **GPU profiling table** (from Day 33) — include in your report

---

# WEEK 6 (Days 35–40): Advanced Sequences + Capstone Preparation

---

## Day 35 — Improving the LSTM: features beyond raw addresses

**Why this day matters:** Raw memory addresses are a weak feature — they change between runs of the same program. What matters is the *pattern*: stride, PC signature, reuse distance.

### Read (1 hr)
- [Hawkeye paper](https://www.cs.utexas.edu/users/lin/papers/isca16.pdf) — pages 3–5, specifically the OPTgen algorithm
- This explains how to compute the "optimal" cache decision — your model's ceiling

### Code (3 hrs)
`day35_feature_engineering_sequences.ipynb`:

Add these features to each memory access in your sequence:
```python
def compute_reuse_distance(addresses: list, window: int = 1000) -> list:
    """
    For each access, count how many unique addresses appeared since
    the last access to this address. This is the reuse distance.
    High reuse distance = likely cache miss.
    """
    last_seen = {}
    distances = []
    for i, addr in enumerate(addresses):
        if addr in last_seen:
            # count unique addresses between last_seen[addr] and i
            unique = len(set(addresses[last_seen[addr]:i]))
            distances.append(unique)
        else:
            distances.append(-1)  # first occurrence
        last_seen[addr] = i
    return distances

def pc_signature(pc: int, num_bits: int = 10) -> int:
    """Lower bits of PC uniquely identify the load/store instruction."""
    return pc & ((1 << num_bits) - 1)
```

Tasks:
1. Add reuse distance, PC signature, and stride (consecutive address delta) as features
2. Retrain LSTM with richer feature set — does accuracy improve?
3. SHAP analysis on the new features — which is most predictive?
4. Document: "Adding reuse distance improved accuracy from X% to Y% because..."

---

## Day 36 — Comparing LRU vs your ML policy

**Why this day matters:** This is the core scientific contribution of your capstone. You need a fair comparison.

### Code (3 hrs)
`day36_policy_comparison.ipynb`:

Implement these cache replacement policies from scratch:
```python
class LRUCache:
    """Least Recently Used — the standard baseline."""
    def __init__(self, capacity: int):
        from collections import OrderedDict
        self.cache = OrderedDict()
        self.capacity = capacity
    
    def access(self, address: int) -> bool:
        """Returns True if cache hit, False if miss."""
        if address in self.cache:
            self.cache.move_to_end(address)
            return True
        if len(self.cache) >= self.capacity:
            self.cache.popitem(last=False)  # evict LRU
        self.cache[address] = True
        return False

class MLCache:
    """Your LSTM-guided replacement policy."""
    def __init__(self, capacity: int, model, sequence_length: int = 16):
        self.capacity = capacity
        self.model = model
        self.sequence_length = sequence_length
        # TODO: implement
        pass
    
    def access(self, address: int) -> bool:
        # TODO: use model to decide what to evict
        pass

class OPTCache:
    """Offline optimal — the theoretical ceiling. Requires future knowledge."""
    # Implement Belady's MIN algorithm
    pass
```

Tasks:
1. Run LRU, OPTCache, and MLCache on the same trace
2. Compute hit rates for each
3. Plot: cumulative hit rate over time for all three policies
4. Result table: LRU hit rate | ML hit rate | OPT hit rate | % of OPT achieved by ML

---

## Day 37 — Model optimization: making the predictor fast

**Why this day matters:** A cache replacement predictor must run in ~1 nanosecond to be practical. A full LSTM is too slow. This is the real engineering challenge.

### Code (3 hrs)
`day37_model_optimization.ipynb`:

```python
# Option 1: Quantize to INT8
quantized_model = torch.quantization.quantize_dynamic(
    model, {nn.LSTM, nn.Linear}, dtype=torch.qint8
)

# Option 2: Distill to a smaller model
small_model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 1))
# Train small_model to mimic the LSTM using soft labels

# Option 3: TorchScript for faster inference
scripted_model = torch.jit.script(model)
```

Tasks:
1. Measure inference latency per prediction for: full LSTM | quantized | distilled MLP | TorchScript
2. Measure accuracy for each (does quantization hurt?)
3. **Build a comparison table:**

| Model | Latency (µs) | Accuracy (%) | Model Size (KB) |
|-------|-------------|--------------|-----------------|
| Full LSTM | ? | ? | ? |
| INT8 Quantized | ? | ? | ? |
| Distilled MLP | ? | ? | ? |

4. Conclusion: which would you deploy in a real cache controller? Why?

---

## Days 38–39 — Capstone report writing + visualization polish

### Day 38: Write the report skeleton
Open `projects/project1-cache-predictor/REPORT_TEMPLATE.md` and fill in every section. The report is an IEEE-format document. You must complete:
- Abstract (150 words)
- Introduction (500 words, including the arch mapping table from Day 10)
- Related Work (cite 3 papers: Hawkeye, a random forest hardware paper, a SHAP hardware paper)
- Methodology (500 words with architecture diagram)

### Day 39: Figures and results
Your report needs these figures, properly labeled:
1. System diagram: memory access → feature extraction → LSTM → eviction decision
2. Training curves (loss + accuracy)
3. Hit rate comparison: LRU vs ML vs OPT (bar chart + time series)
4. SHAP summary plot for top features
5. Latency comparison table (from Day 37)
6. Confusion matrix

---

## Day 40 — Assignment 6: Paper-quality results section

### Assignment 6: The Results Section
**Due:** End of Day 40 | **Push to GitHub**

Produce a standalone `results.md` or `results.ipynb` that contains only:
- All tables and figures from the capstone
- Every result annotated with statistical significance (mean ± std over 3 runs)
- A clear "win" — your ML policy beats LRU by at least X% on at least one benchmark

This is what reviewers at NVIDIA and Apple look at in a portfolio. Not the code — the results.

---

# WEEK 7 (Days 41–50): Capstone Build + Polish + Submit

---

## Days 41–43 — Full capstone integration

Pull everything together into the clean project structure in `projects/project1-cache-predictor/`.

### Day 41: Clean code sprint
- Move all working code from notebooks into `.py` modules
- File structure must be:
```
project1-cache-predictor/
├── README.md                 ← Project overview with results table
├── requirements.txt
├── data/
│   ├── README.md             ← How to get/generate traces
│   └── generate_synthetic.py
├── src/
│   ├── dataset.py            ← CacheDataset class
│   ├── model.py              ← LSTMCachePredictor, MLPCachePredictor
│   ├── policies.py           ← LRUCache, MLCache, OPTCache
│   ├── train.py              ← Training loop + evaluation
│   └── features.py           ← reuse_distance(), pc_signature(), stride()
├── experiments/
│   ├── train_lstm.py         ← Runnable experiment script
│   └── compare_policies.py   ← Reproduces the main results table
├── report/
│   ├── report.pdf            ← IEEE-format report
│   └── figures/
└── tests/
    ├── test_model.py
    └── test_policies.py      ← At least LRU correctness test
```

### Day 42: Tests and reproducibility
```python
# tests/test_policies.py
def test_lru_evicts_oldest():
    cache = LRUCache(capacity=3)
    cache.access(0x100)
    cache.access(0x200)
    cache.access(0x300)
    cache.access(0x400)  # should evict 0x100
    assert cache.access(0x100) == False  # cache miss — it was evicted
    assert cache.access(0x200) == True   # cache hit — still present
```
Write at least 5 tests. Run with `pytest`.

### Day 43: Experiment reproducibility
Your `experiments/compare_policies.py` must:
1. Accept command-line arguments: `--trace_path`, `--cache_size`, `--model_path`
2. Print a clean results table to stdout
3. Save results to `results/run_{timestamp}.json`
4. Run in < 5 minutes on Kaggle GPU

---

## Days 44–46 — README, report finalization, and GitHub polish

### Day 44: The README that gets you hired
Your project README must contain:
1. **One-line description** — "An LSTM-based cache replacement predictor achieving X% hit rate improvement over LRU on SPEC CPU2017 benchmarks"
2. **Results table** at the top (before installation instructions)
3. **Quickstart** — `git clone ... && pip install -r requirements.txt && python experiments/compare_policies.py`
4. **Architecture diagram** — a simple ASCII or image diagram
5. **Link to report PDF**
6. **How to cite** — add a bibtex entry even for a personal project (this signals research maturity)

### Day 45: Report final draft
Complete all sections of the IEEE report. Every figure must have a caption. Every table must have units. Every claim must be supported by a number.

### Day 46: Peer review (mentor)
Your mentor reads the report and asks:
- "Why did you choose LSTM over a transformer?"
- "What would happen to hit rate if cache size doubled?"
- "Which benchmark was hardest for your model? Why?"
Be able to answer all three from your results.

---

## Days 47–48 — Presentation preparation

### Day 47: Build 10-slide deck
`project1-cache-predictor/slides/`

Required slides:
1. Title + one-line result (e.g., "+8% hit rate over LRU")
2. Problem: why cache replacement policy matters (IPC impact)
3. Approach: LRU baseline → feature engineering → LSTM predictor
4. Dataset: what traces, how many accesses, class balance
5. Model architecture diagram
6. Main result: hit rate comparison chart (LRU vs ML vs OPT)
7. Analysis: which benchmarks benefit most and why
8. Latency analysis: is it fast enough to be practical?
9. Lessons learned + limitations
10. Next steps (this leads naturally into Project 2 — CUDA optimization)

### Day 48: 15-minute dry run
Present to your mentor. Time it. They will ask one hard question from Day 46. Answer it in <2 minutes.

---

## Days 49–50 — Final submission + Project 2 kickoff

### Day 49: Final submission checklist
- [ ] All code runs with `python experiments/compare_policies.py`
- [ ] Tests pass: `pytest tests/` — all green
- [ ] Report PDF committed to repo
- [ ] GitHub repo is public
- [ ] README has results table, quickstart, architecture diagram
- [ ] Commit history spans all 50 days (no giant last-day commit)
- [ ] requirements.txt is complete and tested

### Day 50: Project 2 kickoff — CUDA GEMM

You've completed the ML foundation. Now comes the hardware-level differentiator.

Open `projects/project2-cuda-gemm/README.md` for your August plan.

**Before you close the laptop today, write in your journal:**
1. What's the single most important thing you learned in 50 days?
2. Which ML concept maps most directly to your ECE coursework?
3. What question do you still not fully understand? (This becomes a mentor question for next week.)

---

## Final Deliverables Summary

| Deliverable | Where | Status |
|-------------|-------|--------|
| Day 7 Assignment: Hardware EDA | `days/week1/assignment1_hardware_eda.ipynb` | ⬜ |
| Day 12 Assignment: Workload Classifier | `days/week2/assignment2_workload_classifier.ipynb` | ⬜ |
| Day 18 Assignment: Performance Analyst | `days/week3/assignment3_performance_analyst.ipynb` | ⬜ |
| Day 25 Assignment: NN vs XGBoost | `days/week3/assignment4_nn_vs_xgboost.ipynb` | ⬜ |
| Day 34 Assignment: LSTM Predictor v1 | `days/week5/assignment5_lstm_cache_predictor.ipynb` | ⬜ |
| Day 40 Assignment: Results Section | `days/week6/assignment6_results.ipynb` | ⬜ |
| **Capstone Project** | `projects/project1-cache-predictor/` | ⬜ |
| **IEEE Report PDF** | `projects/project1-cache-predictor/report/` | ⬜ |
| **10-slide Deck** | `projects/project1-cache-predictor/slides/` | ⬜ |
