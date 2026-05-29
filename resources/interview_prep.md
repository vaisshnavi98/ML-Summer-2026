# Apple & NVIDIA ML Hardware Interview Prep
### What they actually ask — based on real new grad interview reports

---

## Apple: CPU Verification ML Tool Engineer / AIML Resident

### Round 1: Phone Screen (45 min)
Typical questions from candidates who went through this in 2024–2025:
- "Explain backpropagation to me like I'm a hardware engineer."
- "What's the difference between L1 and L2 regularization? When would you use each?"
- "You have 10,000 benchmark runs and 50 hardware counter features. Walk me through how you'd build a model to predict IPC."
- "What is gradient descent? What's the difference between SGD, Adam, and RMSProp?"

**Prepare:** Be able to explain every ML concept using hardware analogies. Apple hardware engineers are your audience.

### Round 2: Technical (1 hr, coding + ML design)
- LeetCode Medium: typically array manipulation, sliding window, hash maps
- ML system design: "Design a model to detect when a CPU is about to thermal throttle based on performance counter streams."
  - Expected: feature engineering, model choice, real-time constraints, false positive cost
- Deep dive on your project: "You said your LSTM achieved X% hit rate. How did you tune the hyperparameters? What would happen if the cache size doubled?"

### Round 3: Hardware + ML intersection (1 hr)
- "What's a roofline model? Is matrix multiplication on the A17 Pro memory-bound or compute-bound?"
- "Explain how quantization affects model accuracy. Why does Apple use INT8 for on-device inference?"
- "What's the difference between a convolutional layer and a fully connected layer from a memory access pattern perspective?"
- "How does the Apple Neural Engine differ from a GPU for running ML models?"

### What makes Apple candidates stand out
1. Comfort switching between ML vocabulary and hardware vocabulary in the same sentence
2. Understanding of on-device constraints (power, memory, latency — not just accuracy)
3. Experience with model optimization (quantization, pruning, distillation)
4. RTL or Verilog background (very rare in ML candidates)

---

## NVIDIA: GPU Architecture Engineer / HPC Training Engineer

### Round 1: Recruiter screen (30 min)
- Background, motivation, what projects have you done with CUDA or GPU compute?
- If you say "I don't have CUDA experience" it usually ends here. Do Project 2 first.

### Round 2: Technical coding (1 hr)
- LeetCode Medium/Hard: typically graphs, dynamic programming, or systems-level
- Common NVIDIA problem: implement a matrix multiplication — first naive, then optimized
- Follow-up: "How would you use shared memory to speed this up?"
- Follow-up: "What's occupancy? How does it affect your kernel's performance?"

### Round 3: GPU architecture deep dive (1 hr)
- "Walk me through what happens when you launch a CUDA kernel with 256 threads."
- "What's a warp? What's warp divergence? How do you avoid it?"
- "What's the difference between global memory, shared memory, and registers on an NVIDIA GPU?"
- "You have a kernel that's 30% compute-bound and 70% memory-bound according to Nsight. What do you optimize first?"
- "What's the NVIDIA Tensor Core? How does it differ from a regular CUDA core for matrix operations?"
- "Explain the memory hierarchy on an H100. What's HBM3? What bandwidth does it provide?"

### Round 4: Research/project deep dive (1 hr)
- Deep dive on your best project. They will ask: "Explain this line of code."
- "What would you change if you had 3 more months?"
- "How would you scale this to a multi-GPU system?"
- MLPerf knowledge: "Have you looked at the MLPerf training benchmarks? What does MLPerf ResNet-50 test?"

### What makes NVIDIA candidates stand out
1. **Any CUDA code at all.** Most new grad candidates have never written a CUDA kernel.
2. Ability to read and interpret Nsight Compute profiles
3. Understanding of roofline model and how to apply it
4. Knowledge of MLPerf benchmarks and what they measure
5. C++ proficiency (not just Python)

---

## LeetCode Study Plan (September–November)
**Target: 150 problems before applying**

### Priority 1 (do these first — most common at both companies)
- Arrays and hashing: Two Sum, Group Anagrams, Top K Frequent Elements
- Sliding window: Longest Substring Without Repeating Characters, Minimum Window Substring
- Binary search: Find Minimum in Rotated Sorted Array, Search in Rotated Array
- Linked lists: LRU Cache (**this one is literally your capstone!**), Merge K Sorted Lists

### Priority 2 (for NVIDIA especially — systems thinking)
- Graphs: Number of Islands, Clone Graph, Course Schedule
- Dynamic programming: Coin Change, Longest Common Subsequence, Edit Distance
- Heaps: Find Median from Data Stream, Task Scheduler

### Priority 3 (harder, apple rounds 3–4)
- Design: Design Twitter, Design Tic-Tac-Toe
- Advanced DP: Burst Balloons, Regular Expression Matching

**Note:** LRU Cache on LeetCode (Problem 146) is a must-do. You're building it in the capstone anyway.

---

## Systems Design Questions to Practice

### For Apple:
"Design a real-time workload classification system that labels CPU workloads as memory-bound or compute-bound using hardware counters, with a latency budget of 1ms per classification."

Framework:
1. Clarify requirements (latency, accuracy, hardware constraints)
2. Feature extraction pipeline (which counters, sampling rate)
3. Model choice (why XGBoost beats LSTM here — latency budget)
4. Deployment on silicon (what happens in the PMU interrupt handler)
5. Monitoring (how do you know if the model drifts?)

### For NVIDIA:
"Design an ML-based workload profiler that automatically identifies performance bottlenecks in a CUDA application without requiring source code access."

Framework:
1. What signals are available? (Nsight traces, hardware counters, kernel names)
2. What are the bottleneck categories? (compute-bound, memory-bound, synchronization-bound)
3. Feature engineering from kernel traces
4. Model architecture (why a decision tree is better than a neural net here)
5. Integration with developer workflow

---

## VT Alumni Outreach Template

**LinkedIn message to send in September 2026:**

> Hi [Name], I'm a final-year ECE student at Virginia Tech and I came across your profile — really interesting work on [their team/project]. I'm applying to NVIDIA's new grad program this fall and would love to hear briefly about your experience on the [GPU Architecture / ML Systems] team, especially what you wish you'd known going in. No worries if you're too busy — I just wanted to reach out to a fellow Hokie. Thanks!

Keep it under 100 words. Don't ask for a referral immediately — let it come naturally after a reply.

---

## Timeline for Applications

| Date | Action |
|------|--------|
| **Now** | Build projects, push to GitHub, fix all TODOs |
| **August 2026** | CUDA project done. LinkedIn profile updated. |
| **September 1** | Start LeetCode (150 problems by November) |
| **September 15** | Apply to NVIDIA new grad (opens ~Sep) |
| **September 20** | Apply to Apple AIML Resident / Hardware ML roles |
| **September 25** | Send 5 VT alumni LinkedIn messages |
| **October** | Phone screens — expect 2–3 from applications |
| **October–November** | Technical interviews |
| **November–December** | Offers go out |

**Do not wait until January.** Most new grad offers for May 2027 graduation are given out by December.
