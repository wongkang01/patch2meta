# Contamination study: qwen3-32b

Cutoff 2025-04-29; train and dev patches only (test is scored once, after the freeze). Per-patch Spearman over all champions, averaged over patches; 95% intervals from resampling patches.
Contamination shows as a bold row larger before the cutoff than after it.

| measure | before cutoff | after cutoff | before - after |
|---|---|---|---|
| notes: Spearman | +0.100 [+0.075, +0.125] (n=133) | +0.072 [-0.018, +0.156] (n=15) | +0.028 [-0.059, +0.121] |
| reference (mean_reversion): Spearman | +0.210 [+0.192, +0.228] (n=138) | +0.154 [+0.098, +0.209] (n=15) | +0.056 [-0.002, +0.114] |
| **notes gap** (notes - reference) | -0.109 [-0.138, -0.080] (n=133) | -0.082 [-0.171, +0.002] (n=15) | -0.027 [-0.115, +0.071] |
| anon: Spearman | +0.110 [+0.082, +0.135] (n=134) | +0.085 [+0.020, +0.157] (n=15) | +0.025 [-0.050, +0.096] |
| anon gap (anon - reference) | -0.098 [-0.132, -0.067] (n=134) | -0.069 [-0.139, +0.001] (n=15) | -0.030 [-0.107, +0.047] |
| **anon drop** (notes - anon) | -0.008 [-0.034, +0.020] (n=133) | -0.013 [-0.100, +0.071] (n=15) | +0.005 [-0.080, +0.099] |
| recall: Spearman(recalled, actual presence) | +0.132 [+0.121, +0.144] (n=137) | +0.082 [+0.063, +0.101] (n=15) | +0.051 [+0.029, +0.073] |
| persistence: Spearman(presence on P', on P) | +0.892 [+0.882, +0.900] (n=137) | +0.923 [+0.902, +0.940] (n=15) | -0.031 [-0.051, -0.009] |
| **recall excess** (recall - persistence) | -0.759 [-0.773, -0.744] (n=137) | -0.841 [-0.868, -0.817] (n=15) | +0.082 [+0.052, +0.114] |

Recall probe: the model named 100% of champions on average.
