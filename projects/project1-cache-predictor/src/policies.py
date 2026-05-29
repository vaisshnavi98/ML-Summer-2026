"""
src/policies.py — Cache Replacement Policies

Three policies to implement and compare:
  1. LRUCache   — standard baseline (complete on Day 36)
  2. OPTCache   — offline optimal / Belady's MIN (complete on Day 36)
  3. MLCache    — your LSTM-guided policy (complete on Day 36–37)

All three implement the same interface: .access(address) → bool
"""

from collections import OrderedDict, defaultdict
from typing import Optional
import torch


# ─────────────────────────────────────────────────────────────
# Evaluation helper
# ─────────────────────────────────────────────────────────────

def simulate_cache(policy, trace: list) -> dict:
    """
    Run a cache policy on a memory access trace.
    Returns hit/miss statistics.

    Args:
        policy: any cache object with .access(address) -> bool
        trace:  list of int addresses in order

    Returns:
        dict with keys: hits, misses, total, hit_rate
    """
    hits = 0
    misses = 0
    for addr in trace:
        if policy.access(addr):
            hits += 1
        else:
            misses += 1
    total = hits + misses
    return {
        "hits": hits,
        "misses": misses,
        "total": total,
        "hit_rate": hits / total if total > 0 else 0.0,
    }


# ─────────────────────────────────────────────────────────────
# 1. LRU Cache
# ─────────────────────────────────────────────────────────────

class LRUCache:
    """
    Least Recently Used cache.
    This is the baseline every hardware prefetcher paper compares against.

    Complete on Day 36.
    """

    def __init__(self, capacity: int):
        assert capacity > 0, "Cache must have positive capacity"
        self.capacity = capacity
        # TODO Day 36: use OrderedDict to track access order
        # OrderedDict preserves insertion order; move_to_end() updates it
        self.cache: OrderedDict = OrderedDict()

    def access(self, address: int) -> bool:
        """
        Process one memory access.
        Returns True if cache hit, False if cache miss.
        On a miss, load the address (evicting LRU if at capacity).
        """
        # TODO Day 36: implement LRU logic
        # If address in cache: move to end, return True (hit)
        # If not in cache:
        #   if at capacity: remove oldest entry (popitem(last=False))
        #   add address, return False (miss)
        raise NotImplementedError("Complete Day 36")

    @property
    def size(self) -> int:
        return len(self.cache)

    def __repr__(self):
        return f"LRUCache(capacity={self.capacity}, current_size={self.size})"


# ─────────────────────────────────────────────────────────────
# 2. OPT Cache (Belady's Algorithm)
# ─────────────────────────────────────────────────────────────

class OPTCache:
    """
    Belady's MIN / Optimal cache replacement.
    Evicts the cache line that will be used furthest in the future.
    Requires the full trace upfront — NOT usable in real hardware.
    This is the theoretical ceiling for your ML policy to approach.

    Complete on Day 36.
    """

    def __init__(self, capacity: int, full_trace: list):
        assert capacity > 0
        self.capacity = capacity
        self.cache: set = set()
        self.current_idx: int = 0

        # Precompute: for each position in trace, when is this address next used?
        # This is the key insight of Belady's algorithm
        # TODO Day 36: precompute next_use[i] = index of next occurrence of trace[i]
        #              after position i. Set to infinity if not accessed again.
        self.next_use = self._precompute_next_use(full_trace)
        self.trace = full_trace

    def _precompute_next_use(self, trace: list) -> list:
        """
        Returns a list where next_use[i] = the next index j > i where trace[j] == trace[i].
        If trace[i] is never accessed again, next_use[i] = float('inf').

        This is O(n) with a reverse pass.
        """
        # TODO Day 36: implement the precomputation
        # Hint: scan backwards, maintain last_seen dict
        raise NotImplementedError("Complete Day 36")

    def access(self, address: int) -> bool:
        """Process one memory access, using future knowledge to evict optimally."""
        # TODO Day 36: implement OPT eviction
        # If hit: update current_idx, return True
        # If miss:
        #   if at capacity: evict the line with the largest next_use value
        #   load address, update current_idx, return False
        raise NotImplementedError("Complete Day 36")


# ─────────────────────────────────────────────────────────────
# 3. ML-Guided Cache (your model)
# ─────────────────────────────────────────────────────────────

class MLCache:
    """
    LSTM-guided cache replacement policy.

    Decision logic:
    - When a miss occurs and the cache is full, we must evict one line.
    - For each line currently in cache, run the model to predict P(reuse).
    - Evict the line with the lowest P(reuse).

    This is the core contribution of your capstone.
    Complete on Days 36–37.
    """

    def __init__(
        self,
        capacity: int,
        model,                       # LSTMCachePredictor
        feature_extractor,           # FeatureExtractor from features.py
        sequence_length: int = 16,
        device: str = "cpu",
    ):
        assert capacity > 0
        self.capacity = capacity
        self.model = model
        self.model.eval()
        self.feature_extractor = feature_extractor
        self.sequence_length = sequence_length
        self.device = device

        self.cache: dict = {}        # address → metadata
        self.history: list = []      # recent access history (last seq_len accesses)

    def access(self, address: int) -> bool:
        """
        Process one memory access using the ML model.
        Returns True (hit) or False (miss).
        """
        # Update access history
        self.history.append(address)
        if len(self.history) > self.sequence_length * 2:
            self.history = self.history[-self.sequence_length * 2:]

        if address in self.cache:
            # Cache hit
            self.cache[address]["last_access"] = len(self.history)
            return True

        # Cache miss — need to load this address
        if len(self.cache) >= self.capacity:
            # Must evict — use model to decide which line to evict
            victim = self._select_victim()
            del self.cache[victim]

        self.cache[address] = {"last_access": len(self.history)}
        return False

    def _select_victim(self) -> int:
        """
        Use the model to pick which cache line to evict.
        Evict the line with the lowest predicted P(reuse).

        TODO Day 37: implement this.
        For each address currently in cache:
        1. Build a feature sequence (last seq_len accesses leading up to this address)
        2. Run through self.model to get P(reuse)
        Store scores, return the address with the minimum score.
        """
        if len(self.history) < self.sequence_length:
            # Not enough history — fall back to random eviction
            import random
            return random.choice(list(self.cache.keys()))

        # TODO Day 37: implement model-guided eviction
        # Hint: build feature tensors for each candidate, batch them, run model once
        raise NotImplementedError("Complete Day 37")

    def __repr__(self):
        return f"MLCache(capacity={self.capacity}, loaded={len(self.cache)})"
