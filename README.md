# UDA Scene Classification Toolkit (PyTorch)

This package implements the paper's three components:
- **A. Enhanced Adaptive Incremental Clustering** (`EnhancedAdaptiveClusterer`) with a learnable merge gate (`MergeGate`).
- **B. Uncertainty-Aware Pseudo-Labeling** (`PseudoLabeler`) with dynamic thresholds and reliability.
- **C. Deep Learning–based Pareto Front Generation** (`DeepParetoRanker`) trained with pseudo-labels.

## Usage
```
python demo.py
```

## Plug in your equations
Update these hooks to match the manuscript:
- `PseudoLabeler.compute_threshold_tau_c(...)` ← Eq. (Toc)
- `PseudoLabeler.compute_confidence_gamma_c(...)` ← Eq. (γ_c)
- `PseudoLabeler.reliability_score(...)` ← Eq. (ρ)

You can also replace `EnhancedAdaptiveClusterer._default_merge_features(...)` with your exact proximity/density/similarity features for `NN_merge`.
