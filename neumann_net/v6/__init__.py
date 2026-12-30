# -*- coding: utf-8 -*-
"""NeumannNet v6.0: Mathematically Principled WSP Architecture.

Unifies three zero-bloat algebraic innovations on top of the frozen v5.4 baseline:
  1. O(log2 T) Dyadic Semigroup-Scan Core (`core_v6.py`),
  2. Parameter-Free Canonical Hadamard-Bound Multi-Width `Span-MAR` (`-1.31M` params subtraction!),
  3. Strictly-Causal Orthogonal Subspace Latent Write-Back (`OSLW`) for 0-CoT multi-hop reasoning.
"""
