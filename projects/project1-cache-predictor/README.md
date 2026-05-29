# Project 1: ML Cache Replacement Predictor
### Target: Apple on-device memory management · NVIDIA GPU cache hierarchy

---

## Result (fill this in on Day 49)

| Policy | Hit Rate | vs LRU | vs OPT |
|--------|----------|--------|--------|
| LRU (baseline) | ?% | — | ?% of OPT |
| **ML Predictor (ours)** | **?%** | **+?%** | **?% of OPT** |
| OPT (ceiling) | ?% | +?% | 100% |

*Tested on SPEC CPU2017 / synthetic traces, cache size = 256 entries*

---

## Quickstart

```bash
git clone <your-repo>
cd project1-cache-predictor
pip install -r requirements.txt

# Generate synthetic traces (if you don't have Champsim)
python data/generate_synthetic.py --n_accesses 100000 --output data/traces/synthetic.csv

# Train the model
python experiments/train_lstm.py --trace data/traces/synthetic.csv --epochs 50

# Compare policies
python experiments/compare_policies.py --trace data/traces/synthetic.csv --model models/best_model.pt
```

---

## Architecture

```
Memory Access Sequence
        │
        ▼
┌───────────────────┐
│  Feature Extractor │  reuse_distance, PC_signature, stride, address_delta
└───────────────────┘
        │
        ▼
┌───────────────────┐
│   LSTM Encoder    │  2 layers, hidden=128, dropout=0.2
│  (seq_len=16)     │  Input: (batch, 16, num_features)
└───────────────────┘
        │
        ▼
┌───────────────────┐
│  Binary Classifier │  Linear(128, 1) + Sigmoid
└───────────────────┘
        │
        ▼
  P(cache hit) ∈ [0,1]
        │
        ▼
┌───────────────────┐
│  Eviction Policy  │  Evict line with lowest P(reuse)
└───────────────────┘
```

---

## File Structure

```
project1-cache-predictor/
├── README.md
├── requirements.txt
├── data/
│   ├── README.md
│   └── generate_synthetic.py
├── src/
│   ├── __init__.py
│   ├── dataset.py
│   ├── model.py
│   ├── policies.py
│   ├── features.py
│   └── train.py
├── experiments/
│   ├── train_lstm.py
│   └── compare_policies.py
├── models/              ← saved .pt files (gitignored, >10MB)
├── results/             ← JSON result files
├── report/
│   ├── report.pdf       ← IEEE format
│   └── figures/
├── slides/
│   └── presentation.pdf
└── tests/
    ├── test_model.py
    └── test_policies.py
```

---

## Related Work

This project is directly inspired by:
- **Hawkeye (ISCA 2016):** Predicts OPT using program counter signatures. [Paper](https://www.cs.utexas.edu/users/lin/papers/isca16.pdf)
- **Glider (ISCA 2015):** Uses a perceptron to predict cache line reuse.
- **LSTM prefetcher (2019):** LSTM-based memory access prediction. [arXiv](https://arxiv.org/abs/1902.08064)

Read at least the Introduction and Methodology sections of each before writing your report.

---

## Report Outline (IEEE Format)

Fill in `report/report.md`:

### Abstract (150 words)
[What you did, how you did it, main result]

### 1. Introduction
- Why cache replacement policy matters (cite IPC impact numbers)
- Why ML is a natural fit (sequence prediction, learned patterns)
- Architecture mapping table (from Day 10 exercise)
- Contributions: (1) feature engineering for sequences, (2) LSTM predictor, (3) quantized deployment analysis

### 2. Background
- Cache replacement policies: LRU, LFU, OPT
- What is reuse distance?
- Prior ML-for-caches work (cite 3 papers above)

### 3. Methodology
- Dataset: trace format, preprocessing, train/val/test split
- Feature engineering: reuse distance, PC signature, stride
- Model: LSTM architecture, training setup
- Evaluation: hit rate metric, baseline comparisons

### 4. Results
- Main results table
- Per-benchmark breakdown
- Latency analysis (can this run in hardware?)
- SHAP analysis

### 5. Discussion
- Where does ML beat LRU most? (workloads with learnable patterns)
- Where does it fail? (random access, adversarial patterns)
- Deployment considerations: Apple Neural Engine vs NVIDIA GPU

### 6. Conclusion and Future Work
- Summary of results
- Future: extend to prefetching, try transformer instead of LSTM
