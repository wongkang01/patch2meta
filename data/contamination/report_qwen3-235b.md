# Contamination study: qwen3-235b

Cutoff 2025-07-22; train and dev patches only (test is scored once, after the freeze). Per-patch Spearman over all champions, averaged over patches; 95% intervals from resampling patches.
Contamination shows as a bold row larger before the cutoff than after it.

| measure | before cutoff | after cutoff | before - after |
|---|---|---|---|
| notes: Spearman | +0.100 [+0.076, +0.125] (n=143) | +0.064 [-0.024, +0.155] (n=10) | +0.036 [-0.063, +0.125] |
| reference (mean_reversion): Spearman | +0.207 [+0.189, +0.226] (n=143) | +0.167 [+0.105, +0.239] (n=10) | +0.039 [-0.034, +0.105] |
| **notes gap** (notes - reference) | -0.106 [-0.136, -0.077] (n=143) | -0.103 [-0.224, +0.018] (n=10) | -0.003 [-0.126, +0.123] |
| anon: Spearman | +0.098 [+0.075, +0.119] (n=143) | +0.095 [+0.015, +0.173] (n=10) | +0.003 [-0.077, +0.086] |
| anon gap (anon - reference) | -0.109 [-0.136, -0.082] (n=143) | -0.073 [-0.166, +0.031] (n=10) | -0.036 [-0.146, +0.057] |
| **anon drop** (notes - anon) | +0.003 [-0.020, +0.023] (n=143) | -0.031 [-0.142, +0.094] (n=10) | +0.033 [-0.093, +0.140] |
| recall: Spearman(recalled, actual presence) | +0.274 [+0.265, +0.283] (n=138) | +0.179 [+0.138, +0.216] (n=10) | +0.095 [+0.056, +0.137] |
| persistence: Spearman(presence on P', on P) | +0.894 [+0.885, +0.903] (n=138) | +0.912 [+0.885, +0.934] (n=10) | -0.017 [-0.041, +0.011] |
| **recall excess** (recall - persistence) | -0.620 [-0.632, -0.609] (n=138) | -0.733 [-0.757, -0.707] (n=10) | +0.113 [+0.084, +0.140] |

Recall probe: the model named 100% of champions on average.
