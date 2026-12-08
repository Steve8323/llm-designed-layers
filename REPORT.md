Astra zero-shot beat both matched-budget RL and random on the frozen winner's mean fresh-seed test composite. Astra recursive beat both matched-budget RL and random on the frozen winner's mean fresh-seed test composite. Both 48-evaluation Astra conditions also beat the 960-evaluation RL/random winners on this mean proxy test score. Recursion's selected winner had 0.0015 lower (better) test composite than zero-shot. This mean difference is smaller than either seed standard deviation; a reliable recursion benefit is not established. The exact pooled rank order did not survive every measured scale. Proxy-to-scale Spearman correlations were 0.945 at 1,000,000 parameter cap (n=13), -0.107 at 10,000,000 parameter cap (n=13). Exploratory reranking found a useful recursive portfolio candidate: original #3, Shifted attention with diagonal side memory, scored 0.3452 ± 0.0071 across fresh proxy seeds and 0.1428 in one L40S 10M run. This test-informed selection is not a robust replicated 10M result.

**Status: Requested primary experiment complete; optional final diagnostics blocked by Modal workspace disabled.** Report generated 2026-11-15T19:26:07+00:00. All performance numbers below come from saved runs; cost figures are explicitly estimates or accounting bounds, not invoices.

All BRIEF-required primary stages, conventional Q/K/V/O controls and all-third supplemental scale checks completed. The optional final A100 panel returned 13/20 planned results before `Modal ConflictError: workspace is disabled`. The cause of the workspace disable is not established.

Unfinished optional work: 2 seed606 diagnostic results; 5 lower-learning-rate runs; 3 recursive-candidate A100 replications. No lower-LR conclusion or replicated 10M claim for the extra recursive candidate is available.

No task-owned paid executor remains active and no automatic retry is scheduled. [Final blocker receipt](artifacts/final_blocker.json).

Shutdown verification: all 9 task-owned Modal apps are stopped with zero tasks. [Shutdown receipt](artifacts/shutdown_receipt.json), [provider app inventory](artifacts/app_inventory_final.json).

![Measured search, fresh-seed validation, and scale transfer](artifacts/results.png)

Figure: the proxy test point averages three seeds; each larger-size point uses one seed. Training length, context and layer count increase at scale. All curves use the frozen primary winners; the standard softmax control is posthoc.

The posthoc 10M sensitivity panel remains partial despite the primary completion receipt.

The posthoc recursive-candidate scale replication remains partial despite the primary completion receipt.

## Fixed protocol

Requested search budget: E=48 candidate-training slots per matched condition; extended RL/random=960 slots each. Recursive Astra uses 4 rounds of 12 proposals. RL/random low-budget results are the first 48 slots of their longer runs, not independent search repeats.

Lower composite is better: `(LM cross-entropy / ln(256) + recall cross-entropy / ln(16) + copy cross-entropy / ln(16) + count cross-entropy / ln(16)) / 4`. Losses are in nats. Synthetic normalization uses the 16 valid answer classes although the common output layer predicts 256 tokens. All four raw task losses remain available in JSON; accuracies are computed on labeled positions only.

TinyShakespeare bytes are split contiguously 80% training, 10% architecture-selection validation, 10% final test; windows never cross split boundaries. Synthetic tasks are 24 distinct key/value pairs with eight queries, eight marked items selectively copied from 32 items, and prefix binary counting modulo 16. Training, selection, and final scoring use different RNG streams. During primary search, validation data choose architectures and feed recursive prompts; final-test data do neither. The explicitly marked posthoc analyses later use fresh-seed final-test scores. Fixed evaluation examples are shared across candidates and fresh weight seeds.

Proxy recipe: 100,000 parameter cap, 2 untied residual layers, 1200 AdamW steps, batch 16, sequence 64, seed 0. Tasks alternate round-robin. Each candidate uses the same recipe; no candidate-specific hyperparameter search. Fresh seeds: [101, 202, 303], unchanged proxy training budget, final-test scoring. Scale recipe: 2400 steps, batch 16, sequence 128, one seed (404), final-test scoring; requested caps [1000000, 10000000] with layers [4, 6].

Model optimization uses AdamW, learning rate 0.003 at the proxy and 0.001 at scale, weight decay 0.01 and gradient-norm clipping at 1.0. The GRU controller has hidden size 64, batches of 24 candidates, Adam learning rate 0.003, leave-one-out advantages, entropy weight 0.001 and gradient clipping at 5.0; its reward is negative composite loss capped at 3. Thus the 48-evaluation RL prefix has two policy updates and the 960-evaluation run has 40. No controller hyperparameter sweep or search-run replication was performed.

The DSL has up to 12 typed elementary instructions, one or four heads, causal pairwise masks after every pairwise operation, and a shared embedding/position, pre-normalized residual block and 2× ReLU feed-forward scaffold. Dead instructions are removed before counting parameters. Width is the largest multiple of four under the cap, so actual counts vary. The fixed 0.9 decay is an elementary scalar scan; it is not a hidden Mamba block. The pairwise implementation materializes score matrices and makes no linear-runtime claim.

Selection takes each condition’s three distinct canonical programs with lowest validation composite. Fresh tests preserve that order. Scale takes the frozen first two plus both softmax baselines. Identical canonical programs can share retraining across conditions; search slots are actually retrained, including duplicates. Numerical failures receive a score penalty and are ineligible for selection; fatal infrastructure errors stop execution.

Corpus bytes: 1,115,394; SHA-256 `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`. [Corpus source](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt).

## Search results

| Condition | Slots returned / planned | Successful | Syntax-canonical unique | Duplicate slots | Best validation composite | Best program |
|---|---:|---:|---:|---:|---:|---|
| Astra zero-shot | 48 / 48 | 48 | 48 | 0 | 0.3846 | Previous-key current-value attention |
| Astra recursive | 48 / 48 | 48 | 48 | 0 | 0.3025 | Nonlinear contextual keys |
| RL 48 | 48 / 48 | 48 | 46 | 2 | 0.6160 | rl_0002 |
| RL 960 | 960 / 960 | 960 | 736 | 224 | 0.6160 | rl_0002 |
| Random 48 | 48 / 48 | 48 | 48 | 0 | 0.6401 | random_0032 |
| Random 960 | 960 / 960 | 960 | 852 | 108 | 0.6125 | random_0617 |
| Hand baselines | 6 / 6 | 6 | 6 | 0 | 0.5492 | softmax_4h |

Syntax-canonical equality removes dead code and renumbers registers; it does not prove algebraic or functional equivalence. Head count remains part of the key even for programs without pairwise operations, so equivalent token-only computations with different head metadata can be counted as distinct.

| Condition | Actual parameter range | Width range | Successful training input tokens | Candidate execution seconds |
|---|---:|---:|---:|---:|
| Astra zero-shot | 90,216–99,944 | 52–68 | 58,982,400 | 289.81 |
| Astra recursive | 90,216–98,056 | 52–60 | 58,982,400 | 340.62 |
| RL 48 | 98,176–99,944 | 64–72 | 58,982,400 | 231.27 |
| RL 960 | 98,056–99,944 | 60–72 | 1,179,648,000 | 4024.51 |
| Random 48 | 98,176–99,944 | 64–72 | 58,982,400 | 185.22 |
| Random 960 | 98,056–99,944 | 60–72 | 1,179,648,000 | 3933.59 |
| Hand baselines | 98,056–99,840 | 60–64 | 7,372,800 | 36.97 |

Input-token counts include padding and unlabeled synthetic positions. Failed candidates are excluded from completed-token totals, but their recorded execution time is included. Low-budget RL/random rows overlap their extended prefixes and must not be added to them as independent work.

| Condition | Best after 12 | 24 | 48 | 96 | 192 | 480 | 960 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Astra zero-shot | 0.5336 | 0.3846 | 0.3846 | — | — | — | — |
| Astra recursive | 0.4433 | 0.3221 | 0.3025 | — | — | — | — |
| RL 48 | 0.6160 | 0.6160 | 0.6160 | — | — | — | — |
| RL 960 | 0.6160 | 0.6160 | 0.6160 | 0.6160 | 0.6160 | 0.6160 | 0.6160 |
| Random 48 | 0.6851 | 0.6851 | 0.6401 | — | — | — | — |
| Random 960 | 0.6851 | 0.6851 | 0.6401 | 0.6401 | 0.6160 | 0.6160 | 0.6125 |

| Recursive round | Best in this round | Best so far |
|---:|---:|---:|
| 1 | 0.4433 | 0.4433 |
| 2 | 0.3221 | 0.3221 |
| 3 | 0.3391 | 0.3221 |
| 4 | 0.3025 | 0.3025 |

These are best-so-far validation curves, which cannot worsen by construction. A recursive best-so-far improvement alone does not establish that feedback caused the improvement.

## Fresh-seed validation of every selected top three

Mean ± sample standard deviation across successful fresh seeds; `n` is shown so incomplete retraining cannot look like a three-seed result. Selection rank is fixed before test scoring. Synthetic cells show cross-entropy / accuracy.

| Condition / selection rank | Program | n | Composite | LM loss | Recall CE / accuracy | Copy CE / accuracy | Count CE / accuracy | Parameters / width |
|---|---|---:|---:|---:|---|---|---|---:|
| Astra zero-shot #1 | Previous-key current-value attention | 3 | 0.4323 ± 0.0262 | 2.5285 ± 0.0089 | 0.0329 ± 0.0150 / 99.67 ± 0.20% | 2.2492 ± 0.0980 / 30.47 ± 3.90% | 1.2484 ± 0.2434 / 46.56 ± 10.58% | 94,784 / 56 |
| Astra zero-shot #2 | Sigmoid accumulation attention | 3 | 0.5600 ± 0.0188 | 2.5426 ± 0.0056 | 2.6978 ± 0.0078 / 12.04 ± 1.04% | 1.1248 ± 0.0262 / 59.80 ± 0.37% | 1.1163 ± 0.2308 / 52.04 ± 14.29% | 94,784 / 56 |
| Astra zero-shot #3 | Normalized query-key attention | 3 | 0.5557 ± 0.0098 | 2.5235 ± 0.0050 | 2.7864 ± 0.0253 / 8.46 ± 2.11% | 1.1262 ± 0.0925 / 61.82 ± 2.21% | 0.9889 ± 0.1091 / 64.07 ± 5.66% | 94,784 / 56 |
| Astra recursive #1 | Nonlinear contextual keys | 3 | 0.4308 ± 0.0714 | 2.5159 ± 0.0119 | 1.3216 ± 0.6627 / 61.59 ± 21.53% | 1.1860 ± 0.0769 / 64.55 ± 2.42% | 1.0123 ± 0.0539 / 60.46 ± 3.04% | 90,216 / 52 |
| Astra recursive #2 | Convolutional context keys | 3 | 0.3954 ± 0.0813 | 2.5132 ± 0.0203 | 0.6658 ± 0.9226 / 80.86 ± 28.68% | 1.2120 ± 0.1332 / 64.88 ± 2.77% | 1.2503 ± 0.2902 / 49.74 ± 12.41% | 90,216 / 52 |
| Astra recursive #3 | Shifted attention with diagonal side memory | 3 | 0.3452 ± 0.0071 | 2.4935 ± 0.0139 | 0.0220 ± 0.0040 / 99.71 ± 0.10% | 1.9102 ± 0.1542 / 40.46 ± 5.96% | 0.6498 ± 0.0935 / 75.92 ± 5.63% | 98,056 / 60 |
| RL 48 #1 | rl_0002 | 3 | 0.6457 ± 0.0245 | 2.5199 ± 0.0043 | 2.7924 ± 0.0477 / 7.85 ± 1.89% | 2.2271 ± 0.0310 / 24.67 ± 0.56% | 0.8816 ± 0.2033 / 63.34 ± 17.76% | 99,944 / 68 |
| RL 48 #2 | rl_0011 | 3 | 0.6585 ± 0.0138 | 2.5388 ± 0.0045 | 2.8118 ± 0.0223 / 7.36 ± 1.51% | 2.7654 ± 0.0064 / 9.21 ± 1.02% | 0.4562 ± 0.1336 / 85.01 ± 9.07% | 99,944 / 68 |
| RL 48 #3 | rl_0013 | 3 | 0.6662 ± 0.0081 | 2.5525 ± 0.0032 | 2.8230 ± 0.0188 / 6.64 ± 0.35% | 1.8100 ± 0.0571 / 36.36 ± 1.26% | 1.4797 ± 0.0192 / 36.87 ± 0.67% | 99,840 / 64 |
| RL 960 #1 | rl_0002 | 3 | 0.6457 ± 0.0245 | 2.5199 ± 0.0043 | 2.7924 ± 0.0477 / 7.85 ± 1.89% | 2.2271 ± 0.0310 / 24.67 ± 0.56% | 0.8816 ± 0.2033 / 63.34 ± 17.76% | 99,944 / 68 |
| RL 960 #2 | rl_0224 | 3 | 0.6457 ± 0.0245 | 2.5199 ± 0.0043 | 2.7924 ± 0.0477 / 7.85 ± 1.89% | 2.2271 ± 0.0310 / 24.67 ± 0.56% | 0.8816 ± 0.2033 / 63.34 ± 17.76% | 99,944 / 68 |
| RL 960 #3 | rl_0384 | 3 | 0.6175 ± 0.0030 | 2.5809 ± 0.0119 | 2.6958 ± 0.0091 / 12.34 ± 0.99% | 2.1399 ± 0.0465 / 27.86 ± 0.85% | 0.7218 ± 0.0702 / 78.71 ± 2.56% | 98,176 / 72 |
| Random 48 #1 | random_0032 | 3 | 0.6469 ± 0.0139 | 2.4134 ± 0.0171 | 2.7889 ± 0.0225 / 7.03 ± 2.30% | 1.5302 ± 0.0308 / 44.04 ± 2.21% | 1.6487 ± 0.1221 / 40.98 ± 4.92% | 99,944 / 68 |
| Random 48 #2 | random_0027 | 3 | 0.6779 ± 0.0031 | 2.7927 ± 0.0118 | 2.7689 ± 0.0072 / 9.11 ± 1.21% | 1.9521 ± 0.0248 / 33.17 ± 0.91% | 1.4011 ± 0.0137 / 46.91 ± 0.31% | 98,176 / 72 |
| Random 48 #3 | random_0037 | 3 | 0.6705 ± 0.0146 | 2.5466 ± 0.0126 | 2.8025 ± 0.0257 / 7.36 ± 0.83% | 2.5923 ± 0.1166 / 15.17 ± 4.57% | 0.7682 ± 0.1966 / 76.96 ± 8.47% | 98,176 / 72 |
| Random 960 #1 | random_0617 | 3 | 0.6168 ± 0.0144 | 2.5342 ± 0.0151 | 2.7002 ± 0.0168 / 12.34 ± 0.34% | 2.2590 ± 0.0287 / 24.84 ± 1.05% | 0.6144 ± 0.1477 / 78.83 ± 11.51% | 98,176 / 72 |
| Random 960 #2 | random_0638 | 3 | 0.6303 ± 0.0100 | 2.4267 ± 0.0121 | 2.7338 ± 0.0151 / 10.48 ± 0.64% | 1.9373 ± 0.0965 / 35.06 ± 1.86% | 1.1063 ± 0.0356 / 60.23 ± 2.31% | 99,840 / 64 |
| Random 960 #3 | random_0153 | 3 | 0.6457 ± 0.0245 | 2.5199 ± 0.0043 | 2.7924 ± 0.0477 / 7.85 ± 1.89% | 2.2271 ± 0.0310 / 24.67 ± 0.56% | 0.8816 ± 0.2033 / 63.34 ± 17.76% | 99,944 / 68 |
| Hand baselines #1 | softmax_4h | 3 | 0.5684 ± 0.0218 | 2.5263 ± 0.0179 | 2.7984 ± 0.0191 / 6.61 ± 1.31% | 1.1191 ± 0.1009 / 61.10 ± 1.33% | 1.1229 ± 0.1370 / 55.40 ± 7.60% | 98,056 / 60 |
| Hand baselines #2 | softmax_1h | 3 | 0.5763 ± 0.0023 | 2.5303 ± 0.0143 | 2.7999 ± 0.0153 / 7.68 ± 0.71% | 1.2079 ± 0.0196 / 62.99 ± 0.80% | 1.1179 ± 0.0175 / 56.42 ± 2.05% | 98,056 / 60 |
| Hand baselines #3 | linear_relu | 3 | 0.5765 ± 0.0233 | 2.5317 ± 0.0134 | 2.8047 ± 0.0312 / 7.10 ± 2.02% | 1.2390 ± 0.0824 / 57.13 ± 2.64% | 1.0846 ± 0.1743 / 58.02 ± 13.34% | 98,056 / 60 |

Three seeds measure training variability for these frozen architectures. There is only one search trace per method, so they do not estimate search-run uncertainty or prove statistical superiority.

## Hand baselines at the proxy recipe

The primary one-head and four-head softmax hand baselines are Q/K/V-only attention: they have no learned attention output projection. Conventional Q/K/V/O controls are reported separately below and do not alter the primary search.

| Baseline | Composite | LM loss | Recall loss / accuracy | Copy loss / accuracy | Count loss / accuracy | Parameters / width | Seconds |
|---|---:|---:|---|---|---|---:|---:|
| softmax_1h | 0.5620 | 2.5694 | 2.7960 / 7.23% | 1.1674 / 63.09% | 0.9851 / 63.62% | 98,056 / 60 | 6.99 |
| softmax_4h | 0.5492 | 2.5620 | 2.7685 / 10.74% | 1.0879 / 61.72% | 0.9532 / 63.28% | 98,056 / 60 | 7.21 |
| linear_relu | 0.5624 | 2.5533 | 2.7912 / 6.64% | 1.2022 / 58.59% | 0.9669 / 59.94% | 98,056 / 60 | 6.60 |
| polynomial_squared | 0.6309 | 2.5867 | 2.7948 / 7.42% | 1.3866 / 51.76% | 1.5227 / 39.58% | 98,056 / 60 | 6.83 |
| gated_decay | 0.6294 | 2.4199 | 2.7720 / 9.18% | 1.7804 / 40.04% | 1.2174 / 52.39% | 98,056 / 60 | 5.12 |
| mlp_only | 0.8324 | 2.5876 | 2.7835 / 7.23% | 2.7863 / 4.30% | 2.3675 / 15.82% | 99,840 / 64 | 4.22 |

## Scale transfer

These are longer runs of larger networks under the stated budget, not fully trained production language models. Sequence length and layer count also increase, so this checks transfer of the complete recipe. A single scale seed does not measure scale-training variance.

### Parameter cap 1,000,000

Pooled syntax-canonical candidate Spearman correlation between proxy validation and scale test composite: 0.9449, n=13. This correlation covers the selected pool, not all searched programs.

| Scale rank | Program | Frozen condition membership | Composite | Proxy composite | LM loss | Recall / copy / count accuracy | Actual params / width | Training tokens | Seconds |
|---:|---|---|---:|---:|---:|---|---:|---:|---:|
| 1 | Nonlinear contextual keys | Astra recursive #1 | 0.1944 | 0.3025 | 2.1040 | 99.90% / 97.17% / 59.33% | 956,336 / 152 | 4,915,200 | 19.95 |
| 2 | Convolutional context keys | Astra recursive #2 | 0.2122 | 0.3221 | 2.0976 | 100.00% / 93.36% / 54.61% | 956,336 / 152 | 4,915,200 | 30.62 |
| 3 | Previous-key current-value attention | Astra zero-shot #1 | 0.2254 | 0.3846 | 2.1182 | 100.00% / 90.23% / 55.78% | 994,424 / 164 | 4,915,200 | 18.01 |
| 4 | softmax_4h | Hand baselines #1 | 0.4427 | 0.5492 | 2.3631 | 13.18% / 95.21% / 59.33% | 967,928 / 172 | 4,915,200 | 16.57 |
| 5 | Sigmoid accumulation attention | Astra zero-shot #2 | 0.4527 | 0.5336 | 2.3924 | 15.62% / 82.91% / 72.81% | 994,424 / 164 | 4,915,200 | 23.21 |
| 6 | softmax_1h | Hand baselines #2 | 0.4722 | 0.5620 | 2.2857 | 13.57% / 90.33% / 53.14% | 967,928 / 172 | 4,915,200 | 26.61 |
| 7 | rl_0002 | RL 48 #1, RL 960 #1 | 0.4758 | 0.6160 | 2.3846 | 14.36% / 63.87% / 77.54% | 996,184 / 204 | 4,915,200 | 15.31 |
| 8 | rl_0224 | RL 960 #2 | 0.4758 | 0.6160 | 2.3846 | 14.36% / 63.87% / 77.54% | 996,184 / 204 | 4,915,200 | 8.90 |
| 9 | random_0638 | Random 960 #2 | 0.5152 | 0.6134 | 2.1329 | 15.43% / 65.72% / 55.93% | 961,104 / 184 | 4,915,200 | 15.78 |
| 10 | random_0617 | Random 960 #1 | 0.5633 | 0.6125 | 2.4386 | 15.43% / 35.45% / 70.56% | 981,824 / 224 | 4,915,200 | 8.45 |
| 11 | random_0032 | Random 48 #1 | 0.5763 | 0.6401 | 2.1581 | 15.33% / 64.45% / 35.40% | 996,184 / 204 | 4,915,200 | 13.42 |
| 12 | rl_0011 | RL 48 #2 | 0.5912 | 0.6540 | 2.4823 | 8.30% / 26.27% / 84.61% | 996,184 / 204 | 4,915,200 | 10.80 |
| 13 | random_0027 | Random 48 #2 | 0.6426 | 0.6714 | 2.7899 | 14.94% / 46.68% / 35.64% | 981,824 / 224 | 4,915,200 | 8.72 |

| Condition | Best of frozen top two | Composite | Difference from softmax 1h | Difference from softmax 4h |
|---|---|---:|---:|---:|
| Astra zero-shot | Previous-key current-value attention | 0.2254 | 0.2469 lower (better) | 0.2174 lower (better) |
| Astra recursive | Nonlinear contextual keys | 0.1944 | 0.2779 lower (better) | 0.2484 lower (better) |
| RL 48 | rl_0002 | 0.4758 | 0.0036 higher (worse) | 0.0331 higher (worse) |
| RL 960 | rl_0002 | 0.4758 | 0.0036 higher (worse) | 0.0331 higher (worse) |
| Random 48 | random_0032 | 0.5763 | 0.1040 higher (worse) | 0.1335 higher (worse) |
| Random 960 | random_0638 | 0.5152 | 0.0430 higher (worse) | 0.0725 higher (worse) |
| Hand baselines | softmax_4h | 0.4427 | 0.0295 lower (better) | 0.0000 equal |

The best-of-two scale summary uses scale test results descriptively; it is not an additional independently validated selection. Individual frozen candidates are reported above.

### Parameter cap 10,000,000

Pooled syntax-canonical candidate Spearman correlation between proxy validation and scale test composite: -0.1074, n=13. This correlation covers the selected pool, not all searched programs.

| Scale rank | Program | Frozen condition membership | Composite | Proxy composite | LM loss | Recall / copy / count accuracy | Actual params / width | Training tokens | Seconds |
|---:|---|---|---:|---:|---:|---|---:|---:|---:|
| 1 | Nonlinear contextual keys | Astra recursive #1 | 0.3936 | 0.3025 | 2.4848 | 99.90% / 70.12% / 26.87% | 9,879,496 / 420 | 4,915,200 | 47.68 |
| 2 | random_0638 | Random 960 #2 | 0.4113 | 0.6134 | 2.0308 | 14.45% / 83.30% / 79.47% | 9,859,328 / 512 | 4,915,200 | 22.91 |
| 3 | rl_0002 | RL 48 #1, RL 960 #1 | 0.4182 | 0.6160 | 2.2500 | 13.96% / 72.56% / 88.86% | 9,866,336 / 560 | 4,915,200 | 18.60 |
| 4 | rl_0224 | RL 960 #2 | 0.4182 | 0.6160 | 2.2500 | 13.96% / 72.56% / 88.86% | 9,866,336 / 560 | 4,915,200 | 22.68 |
| 5 | Sigmoid accumulation attention | Astra zero-shot #2 | 0.5064 | 0.5336 | 2.4437 | 14.65% / 58.11% / 68.68% | 9,833,968 / 444 | 4,915,200 | 35.73 |
| 6 | random_0617 | Random 960 #1 | 0.5303 | 0.6125 | 2.3983 | 15.04% / 35.25% / 87.42% | 9,975,408 / 628 | 4,915,200 | 20.42 |
| 7 | rl_0011 | RL 48 #2 | 0.5825 | 0.6540 | 2.4749 | 8.79% / 23.44% / 93.38% | 9,866,336 / 560 | 4,915,200 | 24.12 |
| 8 | random_0032 | Random 48 #1 | 0.5993 | 0.6401 | 2.0752 | 15.14% / 68.55% / 23.33% | 9,866,336 / 560 | 4,915,200 | 27.33 |
| 9 | random_0027 | Random 48 #2 | 0.6008 | 0.6714 | 2.5020 | 15.82% / 51.17% / 39.85% | 9,975,408 / 628 | 4,915,200 | 18.31 |
| 10 | Previous-key current-value attention | Astra zero-shot #1 | 0.6196 | 0.3846 | 2.6439 | 99.22% / 6.64% / 10.45% | 9,833,968 / 444 | 4,915,200 | 50.91 |
| 11 | softmax_4h | Hand baselines #1 | 0.7619 | 0.5492 | 2.5420 | 5.57% / 49.41% / 14.25% | 9,911,528 / 476 | 4,915,200 | 38.00 |
| 12 | softmax_1h | Hand baselines #2 | 0.8234 | 0.5620 | 2.5405 | 7.23% / 24.61% / 12.60% | 9,911,528 / 476 | 4,915,200 | 24.59 |
| 13 | Convolutional context keys | Astra recursive #2 | 0.8694 | 0.3221 | 2.7710 | 5.08% / 5.47% / 10.54% | 9,879,496 / 420 | 4,915,200 | 53.55 |

| Condition | Best of frozen top two | Composite | Difference from softmax 1h | Difference from softmax 4h |
|---|---|---:|---:|---:|
| Astra zero-shot | Sigmoid accumulation attention | 0.5064 | 0.3169 lower (better) | 0.2555 lower (better) |
| Astra recursive | Nonlinear contextual keys | 0.3936 | 0.4297 lower (better) | 0.3683 lower (better) |
| RL 48 | rl_0002 | 0.4182 | 0.4052 lower (better) | 0.3437 lower (better) |
| RL 960 | rl_0002 | 0.4182 | 0.4052 lower (better) | 0.3437 lower (better) |
| Random 48 | random_0032 | 0.5993 | 0.2241 lower (better) | 0.1626 lower (better) |
| Random 960 | random_0638 | 0.4113 | 0.4121 lower (better) | 0.3506 lower (better) |
| Hand baselines | softmax_4h | 0.7619 | 0.0615 lower (better) | 0.0000 equal |

The best-of-two scale summary uses scale test results descriptively; it is not an additional independently validated selection. Individual frozen candidates are reported above.

## Posthoc conventional softmax controls

The primary hand softmax baselines contain Q/K/V projections but omit a learned attention output projection. These additional controls add that output projection (Q/K/V/O) with one or four heads, using the same parameter cap, data, optimizer and training recipe. They were added after the primary search and are outside its E=48/960 budgets. Primary rankings and frozen selections are unchanged.

Control status: complete. [Raw controls and reuse receipts](artifacts/posthoc_controls.json); [control runner](add_controls.py).

Reused exactly matching primary results: standard_softmax_4h (proxy). Reuse does not count as another training run.

| Stage | Control | Successful seeds | Composite | LM loss | Recall loss | Copy loss | Count loss | Parameters / width |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Proxy validation, seed 0 | standard_softmax_4h | 1 | 0.5562 | 2.5599 | 2.7476 | 1.1372 | 1.0041 | 94,784 / 56 |
| Proxy validation, seed 0 | standard_softmax_1h | 1 | 0.5823 | 2.5744 | 2.7461 | 1.2277 | 1.1965 | 94,784 / 56 |
| Fresh test, mean ± sample SD | standard_softmax_1h | 3 | 0.5935 ± 0.0043 | 2.5436 ± 0.0157 | 2.7962 ± 0.0027 | 1.3053 ± 0.1286 | 1.2088 ± 0.0830 | 94,784 / 56 |
| Fresh test, mean ± sample SD | standard_softmax_4h | 3 | 0.5650 ± 0.0104 | 2.5314 ± 0.0088 | 2.7918 ± 0.0229 | 1.2051 ± 0.0563 | 1.0039 ± 0.1513 | 94,784 / 56 |

Proxy control measurements use seed 0; fresh-control summaries use the same three weight seeds as primary retraining. Single-seed rows have no seed standard deviation. All component losses are in nats.

### Q/K/V/O controls at 1,000,000 parameter cap

| Model | Composite | LM loss | Recall loss | Copy loss | Count loss | Actual params / width | Input tokens | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| standard_softmax_1h | 0.3933 | 2.3560 | 1.2258 | 0.4299 | 1.5282 | 994,424 / 164 | 4,915,200 | 19.32 |
| standard_softmax_4h | 0.5121 | 2.3095 | 2.5834 | 0.8151 | 1.1262 | 994,424 / 164 | 4,915,200 | 20.10 |
| Astra zero-shot frozen #1 | 0.2254 | 2.1182 | 0.0014 | 0.3788 | 1.0601 | 994,424 / 164 | 4,915,200 | 18.01 |
| Astra recursive frozen #1 | 0.1944 | 2.1040 | 0.0030 | 0.1209 | 0.9797 | 956,336 / 152 | 4,915,200 | 19.95 |

| Frozen Astra winner | Q/K/V/O comparator | Composite difference | LM loss difference | Recall loss difference | Copy loss difference | Count loss difference |
|---|---|---|---|---|---|---|
| Astra zero-shot #1 | standard_softmax_1h | 0.1679 Astra lower | 0.2378 Astra lower | 1.2244 Astra lower | 0.0511 Astra lower | 0.4681 Astra lower |
| Astra zero-shot #1 | standard_softmax_4h | 0.2867 Astra lower | 0.1913 Astra lower | 2.5820 Astra lower | 0.4363 Astra lower | 0.0661 Astra lower |
| Astra recursive #1 | standard_softmax_1h | 0.1989 Astra lower | 0.2520 Astra lower | 1.2228 Astra lower | 0.3090 Astra lower | 0.5485 Astra lower |
| Astra recursive #1 | standard_softmax_4h | 0.3177 Astra lower | 0.2056 Astra lower | 2.5804 Astra lower | 0.6942 Astra lower | 0.1465 Astra lower |

Each Astra comparator is its original proxy-selected #1, not whichever of its top two performed better at scale. These single-seed scale controls are posthoc diagnostics, not independent search conditions or a new selection step.

### Q/K/V/O controls at 10,000,000 parameter cap

| Model | Composite | LM loss | Recall loss | Copy loss | Count loss | Actual params / width | Input tokens | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| standard_softmax_1h | 0.8515 | 2.5334 | 2.7712 | 2.7566 | 2.6490 | 9,833,968 / 444 | 4,915,200 | 26.93 |
| standard_softmax_4h | 0.7752 | 2.6197 | 2.8066 | 1.9029 | 2.5779 | 9,833,968 / 444 | 4,915,200 | 27.98 |
| Astra zero-shot frozen #1 | 0.6196 | 2.6439 | 0.0693 | 2.8112 | 2.6689 | 9,833,968 / 444 | 4,915,200 | 50.91 |
| Astra recursive frozen #1 | 0.3936 | 2.4848 | 0.0162 | 1.1417 | 1.9653 | 9,879,496 / 420 | 4,915,200 | 47.68 |

| Frozen Astra winner | Q/K/V/O comparator | Composite difference | LM loss difference | Recall loss difference | Copy loss difference | Count loss difference |
|---|---|---|---|---|---|---|
| Astra zero-shot #1 | standard_softmax_1h | 0.2319 Astra lower | 0.1104 Astra higher | 2.7019 Astra lower | 0.0546 Astra higher | 0.0199 Astra higher |
| Astra zero-shot #1 | standard_softmax_4h | 0.1556 Astra lower | 0.0242 Astra higher | 2.7373 Astra lower | 0.9082 Astra higher | 0.0909 Astra higher |
| Astra recursive #1 | standard_softmax_1h | 0.4579 Astra lower | 0.0486 Astra lower | 2.7550 Astra lower | 1.6149 Astra lower | 0.6837 Astra lower |
| Astra recursive #1 | standard_softmax_4h | 0.3816 Astra lower | 0.1348 Astra lower | 2.7904 Astra lower | 0.7613 Astra lower | 0.6127 Astra lower |

Each Astra comparator is its original proxy-selected #1, not whichever of its top two performed better at scale. These single-seed scale controls are posthoc diagnostics, not independent search conditions or a new selection step.

## Posthoc scale checks of frozen third candidates

Fresh-seed instability motivated an additional scale check of every condition’s original third-ranked candidate. This includes all seven condition positions, rather than choosing only candidates with favorable new test scores. The original primary scale pool, correlations and plots remain unchanged. Supplemental runs use the same 1M/10M caps, training recipes and seed 404 as primary scale runs.

Supplemental status: complete. There are 7 syntax-canonical candidate programs in the supplemental request. Exact matches already present in primary scale results are reused. [Supplemental scale results](artifacts/supplemental_scale.json).

| Parameter cap | Condition, frozen rank #3 | Program | Status | Composite | LM loss | Recall loss | Copy loss | Count loss | Actual params / width |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| 1,000,000 | RL 48 #3 | rl_0013 | ok | 0.6189 | 2.4742 | 2.6528 | 1.4478 | 1.5260 | 961,104 / 184 |
| 1,000,000 | RL 960 #3 | rl_0384 | ok | 0.6658 | 2.5091 | 2.5924 | 1.7166 | 1.8203 | 981,824 / 224 |
| 1,000,000 | Random 48 #3 | random_0037 | ok | 0.5997 | 2.4894 | 2.6456 | 1.9094 | 0.8516 | 981,824 / 224 |
| 1,000,000 | Random 960 #3 | random_0153 | ok | 0.4758 | 2.3846 | 2.5836 | 0.8939 | 0.6074 | 996,184 / 204 |
| 1,000,000 | Astra zero-shot #3 | Normalized query-key attention | ok | 0.4739 | 2.3378 | 2.6148 | 0.5109 | 0.9613 | 994,424 / 164 |
| 1,000,000 | Astra recursive #3 | Shifted attention with diagonal side memory | ok | 0.2220 | 2.2158 | 0.0120 | 0.2743 | 1.0677 | 967,928 / 172 |
| 1,000,000 | Hand baselines #3 | linear_relu | ok | 0.4607 | 2.4362 | 2.5603 | 0.1655 | 1.1657 | 967,928 / 172 |
| 10,000,000 | RL 48 #3 | rl_0013 | ok | 0.6284 | 2.4819 | 2.7653 | 1.5158 | 1.4472 | 9,859,328 / 512 |
| 10,000,000 | RL 960 #3 | rl_0384 | ok | 0.6264 | 2.4040 | 2.5778 | 1.4745 | 1.6923 | 9,975,408 / 628 |
| 10,000,000 | Random 48 #3 | random_0037 | ok | 0.5628 | 2.4912 | 2.6605 | 1.7625 | 0.5731 | 9,975,408 / 628 |
| 10,000,000 | Random 960 #3 | random_0153 | ok | 0.4182 | 2.2500 | 2.5498 | 0.6920 | 0.2707 | 9,866,336 / 560 |
| 10,000,000 | Astra zero-shot #3 | Normalized query-key attention | ok | 0.5200 | 2.2950 | 2.6207 | 0.8464 | 1.1520 | 9,833,968 / 444 |
| 10,000,000 | Astra recursive #3 | Shifted attention with diagonal side memory | ok | 0.1428 | 2.0574 | 0.0005 | 0.1441 | 0.4107 | 9,911,528 / 476 |
| 10,000,000 | Hand baselines #3 | linear_relu | ok | 0.4550 | 2.2394 | 2.5676 | 0.7286 | 0.6304 | 9,911,528 / 476 |

All four component losses are in nats. Duplicate condition membership can reference the same measured run; the artifact preserves which candidate was executed or reused.

### Exploratory reranking by fresh-seed means

The following descriptive top two per condition are chosen from its original frozen three using the mean of three successful fresh-seed runs. Those runs were scored on final-test data. Consequently this reranking uses final-test information and is exploratory; the scale results below are not a new independent confirmation. They combine existing primary and supplemental scale measurements without retraining or changing either record.

| Condition | Exploratory rank | Original frozen rank | Program | Fresh-test composite, mean ± sample SD | 1M scale composite | 10M scale composite |
|---|---:|---:|---|---:|---:|---:|
| Astra zero-shot | 1 | 1 | Previous-key current-value attention | 0.4323 ± 0.0262 | 0.2254 | 0.6196 |
| Astra zero-shot | 2 | 3 | Normalized query-key attention | 0.5557 ± 0.0098 | 0.4739 | 0.5200 |
| Astra recursive | 1 | 3 | Shifted attention with diagonal side memory | 0.3452 ± 0.0071 | 0.2220 | 0.1428 |
| Astra recursive | 2 | 2 | Convolutional context keys | 0.3954 ± 0.0813 | 0.2122 | 0.8694 |
| RL 48 | 1 | 1 | rl_0002 | 0.6457 ± 0.0245 | 0.4758 | 0.4182 |
| RL 48 | 2 | 2 | rl_0011 | 0.6585 ± 0.0138 | 0.5912 | 0.5825 |
| RL 960 | 1 | 3 | rl_0384 | 0.6175 ± 0.0030 | 0.6658 | 0.6264 |
| RL 960 | 2 | 1 | rl_0002 | 0.6457 ± 0.0245 | 0.4758 | 0.4182 |
| Random 48 | 1 | 1 | random_0032 | 0.6469 ± 0.0139 | 0.5763 | 0.5993 |
| Random 48 | 2 | 3 | random_0037 | 0.6705 ± 0.0146 | 0.5997 | 0.5628 |
| Random 960 | 1 | 1 | random_0617 | 0.6168 ± 0.0144 | 0.5633 | 0.5303 |
| Random 960 | 2 | 2 | random_0638 | 0.6303 ± 0.0100 | 0.5152 | 0.4113 |
| Hand baselines | 1 | 1 | softmax_4h | 0.5684 ± 0.0218 | 0.4427 | 0.7619 |
| Hand baselines | 2 | 2 | softmax_1h | 0.5763 ± 0.0023 | 0.4722 | 0.8234 |

Neither the supplemental selection nor this reranking changes the headline comparison of original proxy-selected winners. A better score for a former third-ranked candidate exposes selection instability; it does not justify silently replacing the primary winner.

## Bounded posthoc 10M sensitivity panel

The large regressions of several attention candidates at 10M motivated this bounded diagnostic panel. Five predefined representatives were chosen: the original frozen #1 from Astra zero-shot, Astra recursive, RL 960 and Random 960, plus conventional four-head Q/K/V/O softmax. After L40S capacity admission failed, only the final diagnostics and replication moved to A100 GPUs, retaining FP32 and the model/data recipe. The protocol planned seeds 404, 505 and 606 at LR 0.001, plus seed 404 at LR 0.0003 for each representative: 20 A100 diagnostic runs, with no candidate-specific tuning. Actual completion is reported below.

The original L40S seed-404 results are retained as hardware references but are not pooled with A100 seeds. Available-seed summaries and any paired learning-rate comparison below use hardware-matched A100 seed-404 reruns. Primary L40S results remain unchanged. [Capacity fallback receipt](artifacts/capacity_fallback.json).

These diagnostics are posthoc and leave all primary selection, scale results and correlations unchanged. Seed changes affect both initialization and synthetic/training sampling. Three representative-panel seeds do not turn the original single-seed scale ranking into a fully replicated architecture search.

Diagnostic status: BLOCKED. [Measured panel](artifacts/scale_diagnostics.json), [protocol and source-hash receipt](artifacts/diagnostic_protocol.json), [runner](diagnose_scale.py).

### Original learning rate, available-seed summary

| Representative | Program | Successful seeds / 3 | Composite, mean ± sample SD | LM loss | Recall loss | Copy loss | Count loss |
|---|---|---:|---:|---:|---:|---:|---:|
| astra_zero top1 | Previous-key current-value attention | 3 | 0.7056 ± 0.1494 | 2.8179 ± 0.1923 | 1.0168 ± 1.5273 | 2.8040 ± 0.0121 | 2.5959 ± 0.0333 |
| astra_recursive top1 | Nonlinear contextual keys | 3 | 0.3886 ± 0.0505 | 2.3846 ± 0.0678 | 0.0133 ± 0.0106 | 1.1817 ± 0.0950 | 1.9222 ± 0.4862 |
| rl_960 top1 | rl_0002 | 3 | 0.4099 ± 0.0044 | 2.2415 ± 0.0103 | 2.5475 ± 0.0026 | 0.5435 ± 0.0606 | 0.3342 ± 0.0606 |
| random_960 top1 | random_0617 | 2 | 0.5183 ± 0.0010 | 2.4014 ± 0.0091 | 2.5600 ± 0.0002 | 1.7576 ± 0.0407 | 0.2299 ± 0.0474 |
| standard_softmax_4h | standard_softmax_4h | 2 | 0.7740 ± 0.0173 | 2.5993 ± 0.0069 | 2.7976 ± 0.0167 | 1.9290 ± 0.1798 | 2.5581 ± 0.0255 |

Every loss column reports mean ± sample standard deviation across successful A100 seeds at LR 0.001. A failed run is not silently treated as a successful seed; inspect the raw status and successful-seed count.

| Representative | Original L40S seed-404 composite | Matched A100 seed-404 composite |
|---|---:|---:|
| astra_zero top1 | 0.6196 | 0.6100 |
| astra_recursive top1 | 0.3936 | 0.3363 |
| rl_960 top1 | 0.4182 | 0.4090 |
| random_960 top1 | 0.5303 | 0.5176 |
| standard_softmax_4h | 0.7752 | 0.7618 |

### Paired seed-404 learning-rate sensitivity

| Representative | Learning rate | Status | Composite | LM loss | Recall loss | Copy loss | Count loss | Composite change from original LR |
|---|---:|---|---:|---:|---:|---:|---:|---|
| astra_zero top1 | 0.001 | ok | 0.6100 | 2.6628 | 0.0537 | 2.8130 | 2.5666 | reference |
| astra_zero top1 | 0.0003 | not run (blocked) | — | — | — | — | — | — |
| astra_recursive top1 | 0.001 | ok | 0.3363 | 2.3216 | 0.0077 | 1.0823 | 1.4790 | reference |
| astra_recursive top1 | 0.0003 | not run (blocked) | — | — | — | — | — | — |
| rl_960 top1 | 0.001 | ok | 0.4090 | 2.2451 | 2.5458 | 0.5995 | 0.2679 | reference |
| rl_960 top1 | 0.0003 | not run (blocked) | — | — | — | — | — | — |
| random_960 top1 | 0.001 | ok | 0.5176 | 2.3950 | 2.5599 | 1.7864 | 0.1964 | reference |
| random_960 top1 | 0.0003 | not run (blocked) | — | — | — | — | — | — |
| standard_softmax_4h | 0.001 | ok | 0.7618 | 2.5944 | 2.8094 | 1.8019 | 2.5400 | reference |
| standard_softmax_4h | 0.0003 | not run (blocked) | — | — | — | — | — | — |

**No lower-learning-rate run completed. No learning-rate effect or optimized-recipe conclusion is available.**


The planned paired A100 comparison fixes GPU class, seed, architecture, parameter cap and training duration while changing one common learning rate. Any measured diagnostic would not replace the primary L40S LR-0.001 result or establish a generally optimized learning rate.

The harness gained an optional learning-rate argument for this diagnostic only. Its default preserves the primary recipe. [Primary harness copy](artifacts/harness_primary.py) and [extended harness](harness.py) remain available; the receipt records:

| Source | SHA-256 |
|---|---|
| Primary harness | `399967ce286386a0500f101250a77bf8df508ce2bd7e12d61cbda8ec8fe6b2bb` |
| Extended harness | `a733c5099081b02dcbafa2c3ef2aea03d32c234d54196e6bfcbddf9b2f04de40` |

## Posthoc replication of the fresh-proxy-selected recursive candidate

This separate analysis chooses the lowest three-seed fresh-proxy mean among the original frozen recursive top three. It does not replace the original proxy-selected #1 in the primary conclusions. Selection uses final-test-scored fresh-proxy results, so it is posthoc and test-informed. After the hardware fallback, the protocol planned three A100 replications at LR 0.001 using seeds 404, 505 and 606. The earlier L40S seed-404 result is preserved as a reference and excluded from any A100 mean.

Candidate: **Shifted attention with diagonal side memory**. Status: **BLOCKED**, 0/3 A100 seeds completed. Modal workspace disabled before launch; no A100 replication claimed. [Replication receipt](artifacts/recursive_scale_verification.json).

| Preserved exploratory measurement | Composite | LM loss / accuracy | Recall loss / accuracy | Copy loss / accuracy | Count loss / accuracy |
|---|---:|---|---|---|---|
| L40S, seed 404, 10M cap | 0.1428 | 2.0574 / 39.87% | 0.0005 / 100.00% | 0.1441 / 95.12% | 0.4107 / 85.55% |

The single L40S result is measured and remains exploratory. No A100 replication or robust three-seed 10M result for this candidate is claimed; comparison of its three-seed scale mean against the diagnostic representatives is unavailable.

## Proposer audit and design attribution

| Call | Event count | Recorded tool executions | Input tokens | Output tokens |
|---|---:|---:|---:|---:|
| recursive_0 | 4 | 0 | 29,120 | 3,256 |
| recursive_1 | 4 | 0 | 32,540 | 3,427 |
| recursive_2 | 4 | 0 | 36,322 | 3,630 |
| recursive_3 | 4 | 0 | 40,046 | 3,503 |
| zero | 4 | 0 | 29,743 | 9,237 |

The requested model is `gpt-6-astra`, invoked through `codex exec -m gpt-6-astra -s read-only --json` with an isolated working directory and no-tools instructions. Read-only mode itself does not prohibit execution; the event audit is the evidence. A tool-event count of zero means no recorded tool invocation in those saved streams. Proposer token counts are reported separately from Modal GPU costs.

| Selected Astra program | Proposer’s nearest published design | Interpretation |
|---|---|---|
| Previous-key current-value attention | Induction-head mechanism described by Olsson et al. (2022), with explicit shifted keys. | Proposer-identified known design or variant; not a discovery claim. |
| Sigmoid accumulation attention | Sigmoid Attention (Ramapuram et al., 2024), with output normalization and no explicit length bias. | Proposer-identified known design or variant; not a discovery claim. |
| Normalized query-key attention | QKNorm (Henry et al., 2020); uses layer normalization rather than its L2 normalization. | Proposer-identified known design or variant; not a discovery claim. |
| Nonlinear contextual keys | Primer (So et al., 2021), loosely related through temporal attention projections; here keys use a nonlinear full-matrix two-tap convolution. | Proposer-identified known design or variant; not a discovery claim. |
| Convolutional context keys | Primer (So et al., 2021), loosely related through causal convolution in attention projections; here only keys use a full-matrix two-tap convolution. | Proposer-identified known design or variant; not a discovery claim. |
| Shifted attention with diagonal side memory | Induction-head attention combined with diagonal fast-weight memory, related to Ba et al. (2016). | Proposer-identified known design or variant; not a discovery claim. |

All Astra proposals retain nearest-design text and rationale in [proposals](proposals/). These are model-supplied attributions, not an exhaustive novelty search. Softmax/multi-head attention is Transformer-family; positive-feature linear attention is known; squared scores are polynomial attention related to BASED’s feature-map mechanism but omit its complete architecture and Taylor terms. Fixed-decay input/output gating is a simple gated recurrence, not an implementation of Mamba or GLA. See [sources and interpretation boundaries](SOURCES.md).

[Independent attribution audit](artifacts/attribution_audit.json) inspects the six selected Astra programs against primary literature. The shifted-key winner instantiates the known induction-head mechanism. Contextual-key variants use a full-matrix two-tap temporal key encoder, related to generalized smeared keys and convolutional attention; they are not full Primer reproductions. Known mechanisms and local recombinations do not establish architectural discovery.

### What improved in the proxy composite

For seed 0 proxy validation only, the recursive winner reduced composite loss by 0.082127 relative to the zero-shot winner. Selective copying contributes 96.09% of the net reduction; counting contributes 6.25%. LM loss changes from 2.52142 to 2.54249 nats, slightly worse, and recall loss also slightly worsens. Both winners reach 100% proxy recall accuracy. The composite is unsaturated, but that recall component saturates.

| Component | Old loss | New loss | Contribution to composite reduction | Share of net reduction |
|---|---:|---:|---:|---:|
| lm | 2.521423 | 2.542492 | -0.000950 | -1.16% |
| recall | 0.011256 | 0.022033 | -0.000972 | -1.18% |
| copy | 1.889984 | 1.014807 | 0.078913 | 96.09% |
| count | 1.103258 | 1.046310 | 0.005135 | 6.25% |

Positive contributions reduce the composite; negative contributions offset the gains. This is arithmetic decomposition of saved measurements, not a causal operation ablation. The two architectures also have different matched-budget widths. It does not establish an LM-quality improvement or predict the fresh-seed and scale results.

## Compute and budget

Primary search, fresh-seed validation, primary scale, Q/K/V/O controls and supplemental third-candidate scale runs use NVIDIA L40S GPUs through Modal. Only the final diagnostic and recursive-replication panels use A100 after a provider-capacity fallback. Both configurations cap each app at four containers, with two physical CPU cores and 8 GiB host memory per container. CPU-only correctness checks do not count as trained-model results. Published rates and wall time produce estimates; actual provider billing receipts are not available in these artifacts.

Pilot history: the initial L4 app built its image but admitted no GPU container and was manually stopped. Two L40S timing/learning pilots used 120 and 1,200 steps. Pilot results are excluded from architecture selection. The full $1.25 pilot reserve conservatively covers all three attempts, image building and startup contingency; it is not actual spend.

Task cap: $25.00. Pilot reserve: $1.2500. Ledger accounted upper including unresolved reservations: $23.5331. Additional two-second scaledown allowance for legacy calls: $0.0105. Combined conservative accounting upper: **$23.5437**. Sum of all historical launch caps: $126.4016 (not simultaneous reserved exposure). Recorded candidate execution time: 10,611.09 seconds. Runtime-rate compute subtotal estimate, weighted by each call's GPU rate: $6.2401.

L40S call caps use 900 seconds execution, 60 seconds startup and two seconds scaledown at $0.00058596/second including capped CPU/memory. A100 diagnostic/replication caps use 300 seconds execution plus the same 62-second allowance at $0.00062696/second, giving $0.22695952 per call. Initial L40S reservations used 960 seconds and omitted scaledown; the explicit legacy allowance above adds it back without rewriting those receipts. CPU and memory use explicit request/limit tuples, retries are disabled, and calls reserve budget before launch. Completed-call accounting uses remote wall time plus 62 seconds startup/cleanup allowance, bounded by the reservation; it is not a bill.

Each new ledger entry stores its own rate, GPU request and timeout. Older entries without those fields use the historical L40S rate; the top-level ledger rate is not applied to A100 calls.

The runtime-rate subtotal includes only recorded candidate execution durations. It excludes pilots, image building, startup/idle time and interrupted work without returned timing. Those omissions are covered by reserves and accounted bounds, not silently treated as free.

| Call | GPU / execution timeout | Candidates | Status | Planned estimate | Launch cap | Accounted upper / reservation | Cumulative accounted |
|---|---|---:|---|---:|---:|---:|---:|
| astra_zero_000 | L40S / 900s | 24 | completed | $0.1043 | $0.5625 | $0.1061 | $1.3561 |
| astra_zero_001 | L40S / 900s | 24 | completed | $0.1043 | $0.5625 | $0.1412 | $1.4973 |
| random_batch000 | L40S / 900s | 24 | completed | $0.1043 | $0.5625 | $0.1023 | $1.5995 |
| rl_batch000 | L40S / 900s | 24 | completed | $0.1043 | $0.5625 | $0.1061 | $1.7056 |
| rl_batch001 | L40S / 900s | 24 | completed | $0.1043 | $0.5625 | $0.1047 | $1.8103 |
| random_batch001 | L40S / 900s | 24 | completed | $0.1043 | $0.5625 | $0.0815 | $1.8918 |
| rl_batch002 | L40S / 900s | 24 | canceled_for_repair | $0.1043 | $0.5625 | $0.5625 | $2.4543 |
| random_batch002 | L40S / 900s | 24 | canceled_for_repair | $0.1043 | $0.5625 | $0.5625 | $3.0168 |
| astra_recursive_round0_000 | L40S / 900s | 12 | canceled_for_repair | $0.0551 | $0.5625 | $0.5625 | $3.5793 |
| astra_recursive_round0_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0773 | $3.6566 |
| rl_batch002_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0725 | $3.7291 |
| rl_batch002_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0920 | $3.8211 |
| random_batch002_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0804 | $3.9015 |
| random_batch002_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.1014 | $4.0029 |
| rl_batch003_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0698 | $4.0728 |
| rl_batch003_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0713 | $4.1441 |
| random_batch003_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0802 | $4.2243 |
| random_batch003_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0840 | $4.3083 |
| astra_recursive_round1_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.1033 | $4.4116 |
| rl_batch004_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0666 | $4.4782 |
| rl_batch004_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.1090 | $4.5872 |
| random_batch004_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.1427 | $4.7299 |
| random_batch004_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.1733 | $4.9031 |
| astra_recursive_round2_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.1224 | $5.0256 |
| rl_batch005_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.1267 | $5.1522 |
| rl_batch005_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.1568 | $5.3090 |
| random_batch005_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.1865 | $5.4956 |
| random_batch005_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.2153 | $5.7109 |
| astra_recursive_round3_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.1298 | $5.8407 |
| rl_batch006_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0647 | $5.9055 |
| rl_batch006_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0959 | $6.0014 |
| random_batch006_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0972 | $6.0985 |
| random_batch006_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.1046 | $6.2031 |
| random_batch007_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0693 | $6.2725 |
| random_batch007_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0724 | $6.3449 |
| rl_batch007_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.1074 | $6.4523 |
| rl_batch007_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.1034 | $6.5557 |
| random_batch008_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0683 | $6.6240 |
| rl_batch008_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0646 | $6.6886 |
| rl_batch008_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0893 | $6.7778 |
| random_batch008_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0963 | $6.8741 |
| rl_batch009_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0760 | $6.9502 |
| rl_batch009_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0830 | $7.0332 |
| random_batch009_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0851 | $7.1183 |
| random_batch009_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0795 | $7.1978 |
| rl_batch010_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0611 | $7.2589 |
| rl_batch010_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0734 | $7.3323 |
| random_batch010_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0643 | $7.3966 |
| random_batch010_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0696 | $7.4662 |
| rl_batch011_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0598 | $7.5261 |
| rl_batch011_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0969 | $7.6229 |
| random_batch011_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0966 | $7.7195 |
| random_batch011_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0960 | $7.8155 |
| rl_batch012_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0612 | $7.8767 |
| random_batch012_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0619 | $7.9385 |
| random_batch012_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0688 | $8.0073 |
| rl_batch012_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0720 | $8.0793 |
| rl_batch013_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0613 | $8.1406 |
| rl_batch013_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0709 | $8.2116 |
| random_batch013_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0654 | $8.2769 |
| random_batch013_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0686 | $8.3456 |
| rl_batch014_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0658 | $8.4113 |
| rl_batch014_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0607 | $8.4721 |
| random_batch014_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0690 | $8.5411 |
| random_batch014_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0732 | $8.6143 |
| random_batch015_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0611 | $8.6754 |
| rl_batch015_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0719 | $8.7473 |
| rl_batch015_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0693 | $8.8166 |
| random_batch015_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0680 | $8.8847 |
| rl_batch016_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0605 | $8.9452 |
| rl_batch016_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0674 | $9.0126 |
| random_batch016_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0652 | $9.0778 |
| random_batch016_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0651 | $9.1429 |
| rl_batch017_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0609 | $9.2038 |
| rl_batch017_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0672 | $9.2710 |
| random_batch017_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0600 | $9.3310 |
| random_batch017_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0641 | $9.3952 |
| rl_batch018_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0601 | $9.4552 |
| random_batch018_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0609 | $9.5161 |
| rl_batch018_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0670 | $9.5831 |
| random_batch018_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0656 | $9.6488 |
| rl_batch019_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0601 | $9.7088 |
| rl_batch019_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0690 | $9.7779 |
| random_batch019_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0599 | $9.8377 |
| random_batch019_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0697 | $9.9074 |
| rl_batch020_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0622 | $9.9697 |
| rl_batch020_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0646 | $10.0343 |
| random_batch020_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0639 | $10.0982 |
| random_batch020_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0721 | $10.1703 |
| rl_batch021_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0949 | $10.2652 |
| rl_batch021_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0964 | $10.3617 |
| random_batch021_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0945 | $10.4562 |
| random_batch021_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0904 | $10.5466 |
| random_batch022_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0606 | $10.6072 |
| random_batch022_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0658 | $10.6729 |
| rl_batch022_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0674 | $10.7404 |
| rl_batch022_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0893 | $10.8297 |
| rl_batch023_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0703 | $10.9000 |
| rl_batch023_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0689 | $10.9689 |
| random_batch023_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0641 | $11.0330 |
| random_batch023_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0670 | $11.1000 |
| rl_batch024_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0623 | $11.1623 |
| rl_batch024_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0663 | $11.2285 |
| random_batch024_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0668 | $11.2953 |
| random_batch024_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0713 | $11.3666 |
| rl_batch025_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0651 | $11.4317 |
| rl_batch025_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0656 | $11.4973 |
| random_batch025_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0613 | $11.5586 |
| random_batch025_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0707 | $11.6293 |
| rl_batch026_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0658 | $11.6951 |
| rl_batch026_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0658 | $11.7609 |
| random_batch026_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0728 | $11.8336 |
| random_batch026_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0645 | $11.8981 |
| rl_batch027_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0656 | $11.9637 |
| rl_batch027_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0713 | $12.0350 |
| random_batch027_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0737 | $12.1086 |
| random_batch027_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0969 | $12.2055 |
| rl_batch028_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0648 | $12.2704 |
| random_batch028_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0700 | $12.3403 |
| random_batch028_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0812 | $12.4216 |
| rl_batch028_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0967 | $12.5183 |
| rl_batch029_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0676 | $12.5859 |
| rl_batch029_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0977 | $12.6836 |
| random_batch029_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0990 | $12.7826 |
| random_batch029_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0977 | $12.8803 |
| rl_batch030_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0661 | $12.9464 |
| rl_batch030_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0703 | $13.0167 |
| random_batch030_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0674 | $13.0841 |
| random_batch030_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0648 | $13.1489 |
| rl_batch031_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0623 | $13.2112 |
| random_batch031_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0788 | $13.2900 |
| random_batch031_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0788 | $13.3687 |
| rl_batch031_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.1072 | $13.4760 |
| rl_batch032_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.1168 | $13.5927 |
| rl_batch032_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.1188 | $13.7116 |
| random_batch032_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.1193 | $13.8309 |
| random_batch032_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.1229 | $13.9538 |
| rl_batch033_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0646 | $14.0184 |
| random_batch033_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0680 | $14.0864 |
| rl_batch033_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0657 | $14.1521 |
| random_batch033_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0673 | $14.2194 |
| rl_batch034_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0640 | $14.2834 |
| rl_batch034_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0641 | $14.3475 |
| random_batch034_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0650 | $14.4125 |
| random_batch034_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0658 | $14.4783 |
| rl_batch035_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0663 | $14.5446 |
| rl_batch035_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0642 | $14.6087 |
| random_batch035_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0655 | $14.6742 |
| random_batch035_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0654 | $14.7396 |
| rl_batch036_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0644 | $14.8041 |
| rl_batch036_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0600 | $14.8641 |
| random_batch036_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0649 | $14.9290 |
| random_batch036_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0659 | $14.9950 |
| rl_batch037_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0599 | $15.0549 |
| random_batch037_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0642 | $15.1191 |
| rl_batch037_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0652 | $15.1843 |
| random_batch037_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0642 | $15.2485 |
| rl_batch038_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0648 | $15.3133 |
| rl_batch038_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0640 | $15.3774 |
| random_batch038_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0654 | $15.4428 |
| random_batch038_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0684 | $15.5112 |
| rl_batch039_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0665 | $15.5777 |
| rl_batch039_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0650 | $15.6426 |
| random_batch039_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0698 | $15.7125 |
| random_batch039_001 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0651 | $15.7776 |
| baselines_000 | L40S / 900s | 6 | completed | $0.0305 | $0.5637 | $0.0580 | $15.8356 |
| validation_seed101_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0732 | $15.9088 |
| validation_seed101_001 | L40S / 900s | 8 | completed | $0.0387 | $0.5637 | $0.0930 | $16.0018 |
| validation_seed202_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0723 | $16.0741 |
| validation_seed202_001 | L40S / 900s | 8 | completed | $0.0387 | $0.5637 | $0.0684 | $16.1425 |
| validation_seed303_000 | L40S / 900s | 12 | completed | $0.0551 | $0.5637 | $0.0638 | $16.2063 |
| validation_seed303_001 | L40S / 900s | 8 | completed | $0.0387 | $0.5637 | $0.0719 | $16.2782 |
| scale_1000000_001 | L40S / 900s | 1 | completed | $0.0410 | $0.5637 | $0.0446 | $16.3228 |
| scale_1000000_002 | L40S / 900s | 1 | completed | $0.0410 | $0.5637 | $0.0498 | $16.3725 |
| scale_1000000_000 | L40S / 900s | 1 | completed | $0.0410 | $0.5637 | $0.0475 | $16.4200 |
| scale_1000000_003 | L40S / 900s | 1 | completed | $0.0410 | $0.5637 | $0.0554 | $16.4754 |
| scale_1000000_004 | L40S / 900s | 1 | completed | $0.0410 | $0.5637 | $0.0467 | $16.5220 |
| scale_1000000_005 | L40S / 900s | 1 | completed | $0.0410 | $0.5637 | $0.0487 | $16.5707 |
| scale_1000000_006 | L40S / 900s | 1 | completed | $0.0410 | $0.5637 | $0.0512 | $16.6219 |
| scale_1000000_007 | L40S / 900s | 1 | completed | $0.0410 | $0.5637 | $0.0518 | $16.6738 |
| scale_1000000_008 | L40S / 900s | 1 | completed | $0.0410 | $0.5637 | $0.0592 | $16.7330 |
| scale_1000000_009 | L40S / 900s | 1 | completed | $0.0410 | $0.5637 | $0.0585 | $16.7915 |
| scale_1000000_010 | L40S / 900s | 1 | completed | $0.0410 | $0.5637 | $0.0679 | $16.8594 |
| scale_1000000_011 | L40S / 900s | 1 | completed | $0.0410 | $0.5637 | $0.0577 | $16.9171 |
| scale_1000000_012 | L40S / 900s | 1 | completed | $0.0410 | $0.5637 | $0.0575 | $16.9746 |
| scale_10000000_000 | L40S / 900s | 1 | completed | $0.0410 | $0.5637 | $0.0473 | $17.0219 |
| scale_10000000_001 | L40S / 900s | 1 | completed | $0.0410 | $0.5637 | $0.0680 | $17.0899 |
| scale_10000000_002 | L40S / 900s | 1 | completed | $0.0410 | $0.5637 | $0.0813 | $17.1712 |
| scale_10000000_003 | L40S / 900s | 1 | completed | $0.0410 | $0.5637 | $0.0728 | $17.2441 |
| scale_10000000_004 | L40S / 900s | 1 | completed | $0.0410 | $0.5637 | $0.0726 | $17.3167 |
| scale_10000000_005 | L40S / 900s | 1 | completed | $0.0410 | $0.5637 | $0.0616 | $17.3783 |
| scale_10000000_006 | L40S / 900s | 1 | completed | $0.0410 | $0.5637 | $0.0605 | $17.4388 |
| scale_10000000_007 | L40S / 900s | 1 | completed | $0.0410 | $0.5637 | $0.0781 | $17.5169 |
| scale_10000000_008 | L40S / 900s | 1 | completed | $0.0410 | $0.5637 | $0.0707 | $17.5876 |
| scale_10000000_009 | L40S / 900s | 1 | completed | $0.0410 | $0.5637 | $0.0889 | $17.6765 |
| scale_10000000_010 | L40S / 900s | 1 | completed | $0.0410 | $0.5637 | $0.0940 | $17.7705 |
| scale_10000000_011 | L40S / 900s | 1 | completed | $0.0410 | $0.5637 | $0.0865 | $17.8571 |
| scale_10000000_012 | L40S / 900s | 1 | completed | $0.0410 | $0.5637 | $0.0774 | $17.9345 |
| posthoc_qkvo_proxy | L40S / 900s | 1 | completed | $0.0100 | $0.5637 | $0.0434 | $17.9779 |
| posthoc_qkvo_seed101 | L40S / 900s | 2 | completed | $0.0141 | $0.5637 | $0.0433 | $18.0211 |
| posthoc_qkvo_seed202 | L40S / 900s | 2 | completed | $0.0141 | $0.5637 | $0.0433 | $18.0645 |
| posthoc_qkvo_seed303 | L40S / 900s | 2 | completed | $0.0141 | $0.5637 | $0.0433 | $18.1078 |
| posthoc_qkvo_scale1000000 | L40S / 900s | 2 | completed | $0.0762 | $0.5637 | $0.0595 | $18.1672 |
| posthoc_qkvo_scale10000000 | L40S / 900s | 2 | completed | $0.0762 | $0.5637 | $0.0685 | $18.2358 |
| supplemental_thirds_1000000_000 | L40S / 900s | 2 | completed | $0.0762 | $0.5637 | $0.1072 | $18.3429 |
| supplemental_thirds_1000000_001 | L40S / 900s | 2 | completed | $0.0762 | $0.5637 | $0.1040 | $18.4470 |
| supplemental_thirds_1000000_002 | L40S / 900s | 2 | completed | $0.0762 | $0.5637 | $0.1184 | $18.5653 |
| supplemental_thirds_1000000_003 | L40S / 900s | 1 | completed | $0.0410 | $0.5637 | $0.1077 | $18.6731 |
| supplemental_thirds_10000000_000 | L40S / 900s | 2 | completed | $0.0762 | $0.5637 | $0.1018 | $18.7748 |
| supplemental_thirds_10000000_001 | L40S / 900s | 2 | completed | $0.0762 | $0.5637 | $0.0955 | $18.8704 |
| supplemental_thirds_10000000_002 | L40S / 900s | 2 | completed | $0.0762 | $0.5637 | $0.1217 | $18.9920 |
| supplemental_thirds_10000000_003 | L40S / 900s | 1 | completed | $0.0410 | $0.5637 | $0.0880 | $19.0800 |
| diagnostic_seed505_001 | L40S / 900s | 1 | canceled_for_capacity | $0.0410 | $0.5637 | $0.5637 | $19.6437 |
| diagnostic_seed505_002 | L40S / 900s | 1 | canceled_for_capacity | $0.0410 | $0.5637 | $0.5637 | $20.2074 |
| diagnostic_seed505_000 | L40S / 900s | 1 | canceled_for_capacity | $0.0410 | $0.5637 | $0.5637 | $20.7711 |
| diagnostic_seed505_003 | L40S / 900s | 1 | canceled_for_capacity | $0.0410 | $0.5637 | $0.5637 | $21.3348 |
| diagnostic_a100_seed404_000 | A100 / 300s | 1 | completed | $0.0439 | $0.2270 | $0.2010 | $21.5358 |
| diagnostic_a100_seed404_001 | A100 / 300s | 1 | completed | $0.0439 | $0.2270 | $0.1683 | $21.7041 |
| diagnostic_a100_seed404_002 | A100 / 300s | 1 | completed | $0.0439 | $0.2270 | $0.2191 | $21.9232 |
| diagnostic_a100_seed404_003 | A100 / 300s | 1 | completed | $0.0439 | $0.2270 | $0.2270 | $22.1501 |
| diagnostic_a100_seed404_004 | A100 / 300s | 1 | completed | $0.0439 | $0.2270 | $0.1363 | $22.2864 |
| diagnostic_a100_seed505_000 | A100 / 300s | 1 | completed | $0.0439 | $0.2270 | $0.0696 | $22.3560 |
| diagnostic_a100_seed505_001 | A100 / 300s | 1 | completed | $0.0439 | $0.2270 | $0.1051 | $22.4611 |
| diagnostic_a100_seed505_002 | A100 / 300s | 1 | completed | $0.0439 | $0.2270 | $0.1230 | $22.5841 |
| diagnostic_a100_seed505_003 | A100 / 300s | 1 | completed | $0.0439 | $0.2270 | $0.1292 | $22.7133 |
| diagnostic_a100_seed505_004 | A100 / 300s | 1 | completed | $0.0439 | $0.2270 | $0.1207 | $22.8340 |
| diagnostic_a100_seed606_000 | A100 / 300s | 1 | completed | $0.0439 | $0.2270 | $0.0687 | $22.9027 |
| diagnostic_a100_seed606_001 | A100 / 300s | 1 | completed | $0.0439 | $0.2270 | $0.0901 | $22.9928 |
| diagnostic_a100_seed606_002 | A100 / 300s | 1 | completed | $0.0439 | $0.2270 | $0.0864 | $23.0792 |
| diagnostic_a100_seed606_003 | A100 / 300s | 1 | blocked_workspace_disabled | $0.0439 | $0.2270 | $0.2270 | $23.3062 |
| diagnostic_a100_seed606_004 | A100 / 300s | 1 | blocked_workspace_disabled | $0.0439 | $0.2270 | $0.2270 | $23.5331 |

Full configuration, run statuses, timestamps and accounting: [spend.json](artifacts/spend.json). Completion receipt records the coordinator’s successful exit from the Modal app context; it is not independently a provider billing receipt or an app-inventory audit.

[Final cost summary](artifacts/final_cost_summary.json) separately records the conservative accounting upper and measured-runtime subtotal estimate; neither is a provider invoice. The independent [shutdown receipt](artifacts/shutdown_receipt.json) records final app states.

## Execution repair and provenance

The final workspace-disable interruption left 2 in-flight calls marked `blocked_workspace_disabled`, each charged its full reserved cap (total $0.4539). Their missing measurements are not scored as architecture failures and are not counted as completed. No retry remains active.

A later L40S diagnostic app waited more than five minutes without an observed admitted container and was stopped. The ledger records 4 calls as `canceled_for_capacity`, charged their full reserved caps ($2.2548). This is provider admission failure, not an architecture failure or measured GPU run. Only the final diagnostic and replication panels switched to A100, with FP32/model/data recipes unchanged and seed-404 baselines rerun on A100 for hardware-matched comparisons. The primary L40S experiment is unchanged.

[Capacity fallback receipt](artifacts/capacity_fallback.json), [provider-capacity log](artifacts/l40s_capacity.log), [A100 configuration](cloud_diag.py), [rate/timeout routing](fallback_runtime.py). Preserved L40S seed-404 references are shown separately and excluded from A100 seed means.

Execution was deliberately stopped after the first 48 RL and 48 random results were saved. The repair added a finite-evaluation-metric guard and split scheduling across up to four GPUs. The model, data, training recipe and seeds were unchanged according to the repair receipt. Completed measured batches were retained; missing interrupted batches were rerun with the same recipe and seeds. No completed final result was dropped.

The ledger records 3 calls as `canceled_for_repair`, charged their full timeout caps (total $1.6876). Their reruns have separate ledger entries and are not hidden from accounting. The interruption receipt contains the cancellation traceback; it is not a failed architecture score.

[Original provenance hashes](artifacts/provenance.json), [repair reason and replacement hashes](artifacts/repair_note.json), [interruption receipt](artifacts/repair_interruption.json). The old provenance snapshot remains historical; the following changed-file hashes identify the repaired implementation.

| File | Original SHA-256 | Repair SHA-256 |
|---|---|---|
| harness.py | `c10567787e234b7e2c2b3a14ee9b8c1556d329ba393d267079f001e531767ed1` | `399967ce286386a0500f101250a77bf8df508ce2bd7e12d61cbda8ec8fe6b2bb` |
| run_experiment.py | `7093aeb5b84fec2104575a248decc50b518a9c23cb17c9e4ab0465cdde030c35` | `90e1e71a11b95f3a46235d24d2ac049a5d520244ccf394ac28a85f986392d8fd` |

## Evidence and limits

- [Protocol](artifacts/protocol.json), [all conditions](artifacts/conditions.json), [frozen selection](artifacts/selected.json), [fresh seeds](artifacts/validation.json), [scale results](artifacts/scale.json), [completion receipt](artifacts/completion.json). Absent links indicate unfinished stages in a partial report.
- [Engine](engine.py), [training/data harness](harness.py), [coordinator](run_experiment.py), [cloud configuration](cloud.py), [causality/type tests](test_engine.py), [target/split tests](test_protocol.py). Run `python test_engine.py` and `python test_protocol.py` for CPU correctness checks; no training is performed by those tests.
- The original parent-directory implementation is preserved. This experiment extends its primitive DSL and GRU REINFORCE policy; it is not a comparison against all possible RL controllers or NAS techniques.
- A short fixed training recipe rewards fast learning. Matched parameter caps do not match FLOPs, memory traffic, latency, or optimizer tuning. The common FFN scaffold may dominate small architectures.
- One text corpus, short contexts, a synthetic suite, one search trace per method and one seed at scale limit generality. Positive transfer here would not establish general language-model or hardware superiority.
- Literature motivation: [Takehi et al.](https://rikiyat.github.io/blog/weight-space-programming/), [Cmpnd dspy-wsp](https://www.cmpnd.ai/blog/weight-space-programming-dspy.html). Design references and current Modal rates are linked in [SOURCES.md](SOURCES.md).

## 2026-11-15 diagnosis: why 10M scored worse than 1M

Cause: the scale recipe used one constant AdamW learning rate (0.001) at every width. At the 10M cap (width 444-580, vs 152-224 at 1M) that rate is too high: training stalls by step ~600 with copy/count at chance, and LM loss rises from 1M to 10M for every architecture, including softmax. Not an architecture effect; depth (4 vs 6 layers) is not the cause.

Measured, Modal L40S, seed 404, same harness data/scoring (`scale_diag/diag.py`, `scale_diag/diag1.json`), composite / LM test loss:

| Model | 1M L4 lr1e-3 | 10M L6 lr1e-3 | 10M L4 lr1e-3 | 10M L6 lr3e-4 | 10M L6 lr1e-4 | 10M L6 lr1e-3 warmup+cosine |
|---|---|---|---|---|---|---|
| softmax_4h | 0.443 / 2.363 | 0.762 / 2.542 | 0.818 / 2.539 | 0.445 / 2.252 | 0.454 / 2.433 | 0.628 / 2.457 |
| Astra zero-shot #1 | 0.225 / 2.118 | 0.620 / 2.644 | 0.620 / 2.698 | **0.200 / 2.012** | 0.250 / 2.250 | 0.476 / 2.295 |

The primary 10M rows reproduce exactly (0.7619, 0.6196). The 10M ranking and the -0.107 proxy/scale correlation were measured under a mistuned LR and should not be used. One seed, one LR grid; a rerun of the full 13-model 10M pool at ~3e-4 was not done.

Rerun of the 10M pool shown on the summary page, LR 3e-4, seeds 404/505/606, L40S (`scale_diag/diag2.json`), mean composite: Astra recursive #1 0.204 (range 0.169-0.266); Q/K/V/O softmax 4h 0.447; RL 960 #1 0.467; random 960 #1 0.533.
