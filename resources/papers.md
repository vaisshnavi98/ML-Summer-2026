# Key Papers to Read
### Sorted by when to read them in the 50-day plan

---

## Week 2 (Days 8–12) — Background Reading

### 1. Hardware Performance Counter ML
**"A Survey of Machine Learning for Computer Architecture and Systems"**
- arXiv: https://arxiv.org/abs/2102.07045
- Read: Abstract, Section 2 (Hardware Performance Counters), Section 4 (Cache Optimization)
- Time: 45 min
- Why: Overview of the whole field your capstone sits in

### 2. Feature Selection for Hardware ML
**"PMC-based Workload Characterization"**
- Search on Google Scholar: "hardware performance counter machine learning workload characterization"
- Read any paper with >100 citations
- Time: 30 min (abstract + figures)
- Why: Justifies your feature selection choices

---

## Week 5–6 (Days 28–40) — Capstone Reference Papers

### 3. Hawkeye (your capstone's main reference)
**"Practical Optimal Cache Replacement via Learning from Optima"**
- https://www.cs.utexas.edu/users/lin/papers/isca16.pdf
- Read: Introduction (p1–2), Section 2 (OPTgen algorithm), Section 5 (Results)
- Time: 1 hr
- Why: This is the seminal paper on ML-guided cache replacement. Cite it in your introduction.

### 4. Glider
**"Applying Deep Learning to the Cache Replacement Problem"**
- https://arxiv.org/abs/1906.03861
- Read: Abstract, Section 2, Section 4 (Evaluation)
- Time: 45 min
- Why: Shows LSTM applied to this exact problem. Your work extends or compares to this.

### 5. LSTM Prefetcher
**"Learning Memory Access Patterns"**
- https://arxiv.org/abs/1803.02329
- Read: Abstract, Sections 1–3
- Time: 30 min
- Why: Directly related work. Distinguish your contribution from theirs in your related work section.

---

## Post-50 Days (August–September) — CUDA and GPU Architecture

### 6. GPU Architecture (NVIDIA Hopper)
**NVIDIA H100 Architecture Whitepaper**
- https://resources.nvidia.com/en-us-tensor-core/gtc22-whitepaper-hopper
- Read: Sections on SM architecture, Tensor Cores, HBM3 memory system
- Time: 1–2 hrs
- Why: NVIDIA interviews expect you to know what's inside an H100

### 7. Roofline Model
**"Roofline: An Insightful Visual Performance Model"**
- https://people.eecs.berkeley.edu/~kubitron/cs252/handouts/papers/RooflineVyNoYellow.pdf
- Read: Fully (it's only 11 pages)
- Time: 1 hr
- Why: This is the primary tool for GPU performance analysis. NVIDIA interviewers will ask about it.

### 8. CUTLASS / cuBLAS
**"CUTLASS: Fast Linear Algebra in CUDA C++"**
- https://github.com/NVIDIA/cutlass/blob/main/media/docs/cutlass_3x_design.md
- Read: Introduction + tiling strategy sections
- Time: 1 hr
- Why: Relevant for Project 2 (CUDA GEMM). Knowing CUTLASS architecture impresses NVIDIA interviewers.

---

## How to Read Papers Efficiently
1. **Abstract first** — do you need this paper? (30 sec)
2. **Figures and tables** — what are the main results? (5 min)
3. **Introduction** — what problem, what approach, what contribution? (10 min)
4. **Methodology** — how did they do it? (15–20 min)
5. **Results** — is their system better than yours? By how much? (10 min)
6. **Skip:** Related work (unless you need citations), proofs, appendices

For your capstone, you need to cite at least 3 papers. These 5 above are your starting set.
