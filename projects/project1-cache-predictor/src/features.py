"""
src/features.py — Feature Engineering for Memory Access Sequences

The key insight: raw addresses are weak features. Patterns are strong.
These functions extract the pattern features that make the LSTM work.

Complete the TODOs during Days 35–36.
"""

import numpy as np
from typing import List, Tuple
from dataclasses import dataclass


@dataclass
class AccessRecord:
    """One memory access event with all extracted features."""
    address: int
    pc: int                      # program counter — which instruction caused this access
    timestamp: int               # access index in the trace
    reuse_distance: float        # how many unique addresses since last access to this address
    stride: int                  # delta from previous address
    pc_signature: int            # lower bits of PC (identifies the instruction)
    is_hit: int                  # 1 = cache hit, 0 = cache miss (label for training)


def compute_reuse_distance(addresses: List[int], window: int = 1000) -> List[float]:
    """
    For each access, compute the number of unique addresses accessed
    since the last access to this same address.

    High reuse distance → likely cache miss (address was evicted).
    Reuse distance = -1 means first occurrence (treat as infinity).

    Args:
        addresses: list of memory addresses in access order
        window: max lookback window (for efficiency on long traces)

    Returns:
        list of float reuse distances, same length as addresses

    TODO Day 35: implement this.
    Hint:
      last_seen = {}
      for i, addr in enumerate(addresses):
          if addr in last_seen:
              distances[i] = len(set(addresses[last_seen[addr]:i]))
          last_seen[addr] = i
    """
    raise NotImplementedError("Complete Day 35")


def compute_strides(addresses: List[int]) -> List[int]:
    """
    Compute the stride (difference) between consecutive addresses.

    stride[i] = addresses[i] - addresses[i-1]
    stride[0] = 0 (no previous address)

    Regular strides (e.g., always +64 bytes) suggest a sequential access
    pattern — these are easy to prefetch and tend to have high cache hit rates.

    TODO Day 35: implement this. It's one line with numpy.
    """
    raise NotImplementedError("Complete Day 35")


def pc_signature(pc: int, num_bits: int = 10) -> int:
    """
    Extract the lower num_bits of a program counter.
    This identifies the load/store instruction that caused the access.

    Each unique PC signature represents a different access pattern.
    Loads with irregular PCs tend to have lower cache hit rates.

    Args:
        pc: full program counter value
        num_bits: how many bits to keep (default 10 → 1024 unique signatures)
    """
    # TODO Day 35: one line
    raise NotImplementedError("Complete Day 35")


def normalize_features(features: np.ndarray) -> np.ndarray:
    """
    Normalize feature matrix to zero mean and unit variance.
    Apply per-feature (column-wise).

    Important: fit the scaler on training data only,
    then apply the same scaler to validation and test data.

    TODO Day 35: implement using (X - mean) / (std + epsilon)
    Use epsilon=1e-8 to avoid division by zero.
    """
    raise NotImplementedError("Complete Day 35")


def build_sequence_dataset(
    records: List[AccessRecord],
    sequence_length: int = 16,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert a list of AccessRecords into (X, y) arrays for training.

    X shape: (N, sequence_length, num_features)
    y shape: (N,) — 1 if cache hit, 0 if miss

    Each sample is a window of sequence_length accesses,
    and the label is whether the NEXT access after the window is a hit.

    Args:
        records: list of AccessRecord objects
        sequence_length: how many past accesses to use as context

    Returns:
        X, y numpy arrays ready for the LSTM

    TODO Day 35: implement the sliding window.
    For i in range(sequence_length, len(records)):
        window = records[i-sequence_length:i]
        label = records[i].is_hit
        ...
    """
    raise NotImplementedError("Complete Day 35")


# ─────────────────────────────────────────────────────────────
# Synthetic trace generator (use if Champsim is unavailable)
# ─────────────────────────────────────────────────────────────

def generate_synthetic_trace(
    n_accesses: int = 100_000,
    cache_size: int = 256,
    working_set_size: int = 1024,
    stride_fraction: float = 0.6,
    random_seed: int = 42,
) -> Tuple[List[int], List[int], List[int]]:
    """
    Generate a realistic synthetic memory access trace.

    Mix of:
    - Sequential/stride accesses (cache-friendly) — stride_fraction of total
    - Random accesses (cache-unfriendly) — 1 - stride_fraction of total
    - Hot pages (small working set accessed repeatedly)

    Returns:
        (addresses, pcs, is_hit) — lists of same length n_accesses

    The is_hit list is computed using LRU simulation.

    This function is complete — use it as-is.
    """
    rng = np.random.RandomState(random_seed)
    addresses = []
    pcs = []

    # Hot set: 10% of working set, accessed 50% of the time
    hot_set = list(range(0, working_set_size // 10))
    cold_set = list(range(working_set_size // 10, working_set_size))

    current_addr = rng.randint(0, working_set_size) * 64  # 64-byte cache lines

    for i in range(n_accesses):
        access_type = rng.random()

        if access_type < 0.5:
            # Hot set access (high reuse, usually cache hits)
            addr = rng.choice(hot_set) * 64
            pc = rng.randint(0x1000, 0x1100)  # few hot PCs
        elif access_type < 0.5 + stride_fraction * 0.5:
            # Sequential stride access
            stride = rng.choice([1, 2, 4, 8]) * 64
            current_addr = (current_addr + stride) % (working_set_size * 64)
            addr = current_addr
            pc = 0x2000 + rng.randint(0, 5) * 4  # few stride loop PCs
        else:
            # Random access (poor locality)
            addr = rng.choice(cold_set) * 64
            pc = rng.randint(0x3000, 0x4000)  # many random PCs

        addresses.append(addr)
        pcs.append(pc)

    # Simulate LRU to get ground-truth hit/miss labels
    from collections import OrderedDict
    cache: OrderedDict = OrderedDict()
    is_hit = []

    for addr in addresses:
        if addr in cache:
            cache.move_to_end(addr)
            is_hit.append(1)
        else:
            if len(cache) >= cache_size:
                cache.popitem(last=False)
            cache[addr] = True
            is_hit.append(0)

    hit_rate = sum(is_hit) / len(is_hit)
    print(f"Synthetic trace: {n_accesses:,} accesses, {hit_rate:.1%} LRU hit rate")
    print(f"  Stride fraction: {stride_fraction:.0%}, Working set: {working_set_size} lines")

    return addresses, pcs, is_hit
