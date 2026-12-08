# Sources and interpretation boundaries

Sources checked 2026-11-15. This file records literature and protocol guidance, not measured experiment results.

- [Takehi et al., Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/), November 2, 2026. Motivation for asking a frontier model to construct neural computations. The architecture experiment here is a new test, not a reproduction of their weight-editing results.
- [Cmpnd, Weight-Space Programming with DSPy](https://www.cmpnd.ai/blog/weight-space-programming-dspy.html), November 13, 2026. Describes a writer loop with a fixed forward-pass budget and separate unseen test cases. The page was retrieved directly with Python urllib after the web tool failed; HTTP 200, 24,046 HTML bytes. No contact or form submission occurred.
- [Vaswani et al., Attention Is All You Need](https://arxiv.org/abs/1706.03762). Nearest design for normalized exponential dot-product attention and multi-head attention. A DSL implementation is a small decoder variant, not an exact reproduction of the original full model.
- [Katharopoulos et al., Transformers are RNNs](https://proceedings.mlr.press/v119/katharopoulos20a.html). Nearest design for positive-feature linear attention. Materializing a causal score matrix is a quadratic implementation of its kernel, not evidence of linear runtime or constant-state inference.
- [Arora et al., Simple linear attention language models balance the recall-throughput tradeoff](https://arxiv.org/abs/2402.18668). BASED combines linear and sliding-window attention. Squared-score attention shares a polynomial-kernel mechanism but is not the complete BASED architecture; its plain squared kernel also differs from the constant-plus-linear-plus-quadratic Taylor feature map.
- [Yang et al., Gated Linear Attention Transformers with Hardware-Efficient Training](https://arxiv.org/abs/2312.06635). GLA uses a matrix-valued recurrent state with input-dependent gating. A fixed scalar decay followed by an output gate is only a simplified gated recurrence.
- [Gu and Dao, Mamba](https://arxiv.org/abs/2312.00752). Mamba makes state-space parameters input-dependent to selectively propagate or forget information. A fixed-decay DSL baseline should not be presented as Mamba.
- The MLP-only baseline is the ordinary positionwise feed-forward component; it has no token mixing beyond any explicitly stated common scaffold. It is not an MLP-Mixer reproduction.

## Protocol audit recommendations

1. Split real text contiguously into training, selection validation, and final test partitions before drawing windows. No window crosses a partition boundary. State that adjacent literary passages remain related and this is not a cross-domain generalization test.
2. Search rewards and recursive prompts may use selection validation only. Freeze top-three membership before fresh-seed runs; score those on final test. Use distinct synthetic random streams for training, selection, and final test; test seeds do not become training seeds.
3. State the aggregate formula in advance and retain all component losses and accuracies. One reasonable loss is an equal task-weight average of cross-entropies normalized by each task's uniform-guess log class count; report lower as better. Raw text loss remains essential because aggregate weighting can change the winner.
4. Match actual trainable parameter counts as closely as width rounding permits; report width and count for every candidate. Count only executed live projections. Also log training tokens and elapsed time: equal parameter counts and candidate counts do not match compute.
5. Count every proposed slot and every actually trained candidate. Canonical duplicates can be separately identified, but silent reuse of cached scores would make equal requested counts unequal training budgets. Invalid outputs must not be silently repaired using observed scores.
6. The existing controller's update depends on batch size. Preserve the same batch size in low- and high-budget RL and use the low-budget prefix of the high-budget run. The high-budget random prefix gives the corresponding low-budget random comparator.
7. Report seed means and sample standard deviations or min/max explicitly. Three training seeds do not quantify variability over different architecture-search runs. Recursive improvement within one trace is evidence for that trace, not a general causal advantage.
8. At scale compare each condition's frozen top two under the same larger-size recipe and token budget; report per-task and aggregate ranking. Short training on TinyShakespeare cannot establish production language-model superiority, even at a larger parameter count.
9. Preserve LLM event streams and audit command/tool events. A read-only sandbox permits execution, so sandbox mode alone is not proof of tool-free reasoning. Prompts should contain the whole DSL and no measured results for zero-shot; start each proposer in an isolated context so repository instructions/results do not leak in through tools.

## Modal cap implementation

Installed SDK inspected: Modal 1.5.1. Its `App.function` supports `timeout`, `startup_timeout`, `retries`, `max_containers`, CPU request/limit tuples, and memory request/limit tuples.

- [Pricing](https://modal.com/pricing): L4 GPU $0.000222/second; L40S $0.000542/second; CPU $0.0000131/core/second; host memory $0.00000222/GiB/second (rates checked on date above).
- [Resource limits and billing](https://modal.com/docs/guide/resources): CPU and memory bill the greater of request or actual usage. Explicitly set both request and limit, for example `cpu=(2,2)` and `memory=(8192,8192)`, instead of assuming a scalar request is a cap.
- [Timeouts](https://modal.com/docs/guide/timeouts): execution timeout excludes startup and resets for every retry. Use `retries=0`, a separate `startup_timeout=60`, and `max_containers=1` for a single capped worker. Account for container lifetime/idle cleanup and build cost separately or leave contingency.

Estimated upper run compute charge with one L4, two physical CPU cores, and 8 GiB capped host memory is `(timeout_seconds + 60) * 0.00026596` dollars, plus explicitly reserved cleanup/build contingency. L40S with the same CPU/memory uses `$0.00058596/second`. These are estimates from published rates, not billed receipts.

Reserve each launch's full cap against the $25 task limit before launch. Stop on errors, record app IDs, and verify app termination. Only replace a reservation with a smaller actual charge if a trustworthy receipt supports it; runtime-times-rate estimates must remain labeled estimates.

## Shifted-key / induction-head attribution

[Olsson et al., In-context Learning and Induction Heads (2022)](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/) describes previous-token heads and explicitly tests smeared keys mixing current and previous-token keys. Astra's zero-shot `Previous-key current-value attention` directly shifts keys to associate the preceding key with the current value. This is a known induction-head mechanism, not evidence of a new attention principle. Its exact program/configuration may differ from the published models.

## Final diagnostic hardware fallback

[Modal GPU documentation](https://modal.com/docs/guide/gpu) states that an `A100` request is priced as the 40 GB option and may be upgraded to an 80 GB A100 without changing its GPU cost. The final sensitivity/replication stage requested A100 after L40S capacity admission stalled; paired seed-404 controls were rerun on A100. Primary experiments remain L40S measurements. Rates are from the same [Modal pricing page](https://modal.com/pricing).
