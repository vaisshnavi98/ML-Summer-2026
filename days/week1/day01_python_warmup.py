"""
Day 1 — Python Warmup: The Parts That Matter for ML
Complete all 10 exercises. Push when done.
"""

# ─────────────────────────────────────────────
# Exercise 1: Write a simple Dataset class
# Used in PyTorch constantly — understand __len__ and __iter__
# ─────────────────────────────────────────────

class HardwareDataset:
    """Mimics a PyTorch Dataset for hardware counter data."""
    
    def __init__(self, data: list):
        # TODO: store data as self.data
        pass
    
    def __len__(self):
        # TODO: return number of samples
        pass
    
    def __getitem__(self, idx):
        # TODO: return the sample at index idx
        pass
    
    def __iter__(self):
        # TODO: make it iterable (hint: use yield)
        pass

# Test it:
# dataset = HardwareDataset([[1.2, 0.3, 450], [0.8, 0.1, 380]])
# print(len(dataset))          # should print 2
# print(dataset[0])            # should print [1.2, 0.3, 450]
# for sample in dataset:
#     print(sample)            # should print each row


# ─────────────────────────────────────────────
# Exercise 2: List comprehensions
# ─────────────────────────────────────────────

benchmarks = [
    {"name": "gcc", "ipc": 1.8, "l1_miss_rate": 0.03},
    {"name": "mcf", "ipc": 0.4, "l1_miss_rate": 0.18},
    {"name": "lbm", "ipc": 0.6, "l1_miss_rate": 0.22},
    {"name": "perlbench", "ipc": 2.1, "l1_miss_rate": 0.01},
    {"name": "xz", "ipc": 1.5, "l1_miss_rate": 0.04},
]

# TODO: Use a list comprehension to get names of all memory-bound benchmarks
# (memory-bound = l1_miss_rate > 0.05)
memory_bound = []  # replace with list comprehension

# TODO: Use a list comprehension to extract just the IPC values
ipc_values = []  # replace with list comprehension

# TODO: Use a list comprehension to normalize IPC values to [0, 1]
# Hint: (x - min) / (max - min)
ipc_normalized = []  # replace with list comprehension


# ─────────────────────────────────────────────
# Exercise 3: Lambda functions
# ─────────────────────────────────────────────

# TODO: Sort benchmarks by ipc (descending) using a lambda
# sorted_by_ipc = sorted(benchmarks, key=lambda ..., reverse=True)
sorted_by_ipc = []

# TODO: Use map() with a lambda to extract l1_miss_rate from each benchmark
miss_rates = []


# ─────────────────────────────────────────────
# Exercise 4: *args and **kwargs
# ─────────────────────────────────────────────

def compute_metrics(*counter_values, metric_name="unnamed", scale=1.0):
    """
    TODO: Implement this function.
    - counter_values: any number of hardware counter readings
    - metric_name: label for the metric
    - scale: multiply all values by this before computing stats
    
    Should return a dict:
    {"metric": metric_name, "mean": ..., "std": ..., "max": ..., "min": ...}
    
    Hint: use Python's built-in sum(), max(), min()
    For std: sqrt(mean of squared deviations)
    """
    pass

# Test:
# result = compute_metrics(1.2, 0.8, 1.5, 0.6, 1.9, metric_name="IPC", scale=1.0)
# print(result)


# ─────────────────────────────────────────────
# Exercise 5: Decorators
# Used in PyTorch's @torch.no_grad(), @staticmethod, etc.
# ─────────────────────────────────────────────

import time

def timer(func):
    """
    TODO: Write a decorator that prints how long func takes to run.
    Format: "benchmark_simulation took 0.023 seconds"
    """
    def wrapper(*args, **kwargs):
        # TODO: record start time, call func, record end time, print duration
        pass
    return wrapper

@timer
def benchmark_simulation(n_samples=100000):
    """Simulates generating n_samples hardware counter readings."""
    import random
    return [random.gauss(1.5, 0.3) for _ in range(n_samples)]

# benchmark_simulation()  # should print timing


# ─────────────────────────────────────────────
# Exercise 6: File I/O — reading benchmark results
# ─────────────────────────────────────────────

import csv
import os

def load_benchmark_csv(filepath: str) -> list[dict]:
    """
    TODO: Load a CSV file where each row is a benchmark result.
    Return a list of dicts, one per row.
    Handle FileNotFoundError gracefully — return empty list and print a warning.
    """
    pass

def save_results_csv(results: list[dict], filepath: str) -> None:
    """
    TODO: Save a list of dicts to a CSV file.
    Use the dict keys as column headers.
    """
    pass

# Test with the synthetic data file if it exists


# ─────────────────────────────────────────────
# Exercise 7: Generators — memory-efficient data loading
# Critical for ML with large datasets
# ─────────────────────────────────────────────

def hardware_trace_generator(filepath: str, batch_size: int = 32):
    """
    TODO: A generator that yields batches of rows from a CSV.
    Each batch should be a list of dicts of size batch_size.
    Why generators? Because loading 10GB of traces into RAM kills your machine.
    """
    pass

# If you implement this correctly:
# for batch in hardware_trace_generator("data.csv", batch_size=16):
#     print(f"Got batch of {len(batch)} samples")
#     break


# ─────────────────────────────────────────────
# Exercise 8: Exception handling in data pipelines
# ─────────────────────────────────────────────

def safe_divide(numerator: float, denominator: float) -> float:
    """
    TODO: Divide numerator by denominator.
    - If denominator is 0: return 0.0 (not an error — just a missing counter)
    - If either is not a number: raise TypeError with a helpful message
    - Otherwise: return the result
    
    This pattern appears constantly in hardware counter normalization.
    """
    pass


# ─────────────────────────────────────────────
# Exercise 9: Dataclasses — cleaner than dicts for structured data
# ─────────────────────────────────────────────

from dataclasses import dataclass, field
from typing import Optional

@dataclass
class BenchmarkResult:
    """
    TODO: Complete this dataclass for a single benchmark run.
    Fields needed:
    - name: str
    - ipc: float
    - l1_miss_rate: float
    - l2_miss_rate: float
    - branch_mispred_rate: float
    - mem_bandwidth_gb: float
    - workload_type: Optional[str] = None  (set after classification)
    
    Add a method: is_memory_bound(self, threshold=0.05) -> bool
    """
    pass

# Test:
# r = BenchmarkResult("mcf", 0.4, 0.18, 0.12, 0.02, 8.5)
# print(r.is_memory_bound())  # True


# ─────────────────────────────────────────────
# Exercise 10: Putting it together
# ─────────────────────────────────────────────

def analyze_benchmarks(csv_path: str) -> dict:
    """
    TODO: Full pipeline — load, analyze, return summary.
    
    Steps:
    1. Load CSV using load_benchmark_csv()
    2. Convert rows to BenchmarkResult objects
    3. Classify each as memory-bound or compute-bound
    4. Compute summary stats using compute_metrics()
    5. Return dict with keys:
       - "total": int — total number of benchmarks
       - "memory_bound": int — count of memory-bound benchmarks  
       - "compute_bound": int — count of compute-bound benchmarks
       - "ipc_stats": dict — from compute_metrics() on all IPC values
       - "top_3_ipc": list — names of top 3 IPC benchmarks
    """
    pass


# ─────────────────────────────────────────────
# Run all tests
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("Running Day 1 exercises...\n")
    
    # Exercise 1
    ds = HardwareDataset([[1, 2, 3], [4, 5, 6]])
    assert len(ds) == 2, "Exercise 1: __len__ failed"
    assert ds[0] == [1, 2, 3], "Exercise 1: __getitem__ failed"
    print("✓ Exercise 1: HardwareDataset")
    
    # Exercise 2
    assert "mcf" in memory_bound and "lbm" in memory_bound, "Exercise 2: memory_bound wrong"
    assert len(ipc_values) == 5, "Exercise 2: ipc_values wrong length"
    print("✓ Exercise 2: List comprehensions")
    
    # Exercise 3
    assert sorted_by_ipc[0]["name"] == "perlbench", "Exercise 3: sort failed"
    print("✓ Exercise 3: Lambda functions")
    
    # Exercise 4
    result = compute_metrics(1.0, 2.0, 3.0, metric_name="test")
    assert result is not None and result["mean"] == 2.0, "Exercise 4: compute_metrics failed"
    print("✓ Exercise 4: *args and **kwargs")
    
    # Exercise 8
    assert safe_divide(10, 2) == 5.0, "Exercise 8: basic division failed"
    assert safe_divide(10, 0) == 0.0, "Exercise 8: zero division failed"
    print("✓ Exercise 8: Exception handling")
    
    print("\n✅ All basic tests passed. Check exercises 5, 6, 7, 9, 10 manually.")
    print("💾 Commit this file with message: 'Day 1: Python warmup complete'")
