# LLM-designed layers

An LLM designs neural-network layers from a box of raw math primitives (multiply, add, exp, relu, argmax, shift, ...). Gradient descent trains each design from scratch and it is scored on held-out data. The same primitive language is searched by REINFORCE and by random search for comparison.

Write-up: **https://stevehou.com/work/llm-designed-layers**

- The LLM got 48 tries. RL and random search got 960 each.
- RL and random search never beat standard softmax attention. The LLM beat it within its first 12 tries.
- Its first design was standard attention, rebuilt from the primitives. Its best designs then changed how keys are formed.

## Results

Search (validation composite, lower is better):

| Proposer | Designs tried | Best |
|---|---:|---:|
| LLM + feedback (4 rounds of 12) | 48 | **0.3025** |
| LLM, one shot | 48 | 0.3846 |
| Random search | 960 | 0.6125 |
| RL (REINFORCE, GRU controller) | 960 | 0.6160 |
| Standard softmax attention (hand-written) | n/a | 0.5492 |

Frozen designs retrained on three fresh seeds, 100K parameters (test composite, mean ± SD):

| Design | Proposer | Composite | Lookup accuracy |
|---|---|---:|---:|
| Shifted attention with diagonal side memory | LLM + feedback | **0.345 ± 0.007** | 99.7% |
| Convolutional context keys | LLM + feedback | 0.395 ± 0.081 | 80.9% |
| Nonlinear contextual keys | LLM + feedback | 0.431 ± 0.071 | 61.6% |
| Previous-key current-value attention | LLM, one shot | 0.432 ± 0.026 | 99.7% |
| Standard softmax attention (Q/K/V/O, 4 heads) | hand-written | 0.565 ± 0.010 | 7.7% |
| Best random-search design | random, 960 | 0.617 ± 0.014 | 12.3% |
| Best RL design | RL, 960 | 0.646 ± 0.025 | 7.9% |

Bigger models (test composite; 2 layers at 100K, 4 at 1M, 6 at 10M; 100K and 10M average three seeds, 1M is one; 10M uses learning rate 3e-4):

| Design | 100K | 1M | 10M |
|---|---:|---:|---:|
| Nonlinear contextual keys (LLM) | 0.431 | 0.194 | **0.204** |
| Standard softmax attention | 0.565 | 0.512 | 0.447 |
| Best RL design | 0.646 | 0.476 | 0.467 |
| Best random design | 0.617 | 0.563 | 0.533 |

Composite = mean of (TinyShakespeare byte LM loss / ln 256) and (lookup, selective-copy and counting losses / ln 16), in nats. Every table, seed and run receipt is in [REPORT.md](REPORT.md).

## The designs

Written as the LLM wrote them, in the repo's primitive language (`proposals/*.json`), with x_t the normalized block input:

| Design | Keys | Extra |
|---|---|---|
| Previous-key current-value attention | k_t = W_k x_{t-1} | none |
| Convolutional context keys | k_t = W_k x_t + W'_k x_{t-1} | none |
| Nonlinear contextual keys | k_t = relu(W_k x_t + W'_k x_{t-1}) | none |
| Shifted attention with diagonal side memory | k_t = W_k x_{t-1} | + q_t ⊙ mean_{s≤t}(k_s ⊙ v_s) |

Queries, values and softmax attention are standard in all four. For each one the LLM also named the closest published design it knew (`nearest_design` in `proposals/`): induction heads with shifted keys (Olsson et al., 2022), Primer's convolutions in attention (So et al., 2021), and fast-weight memory (Ba et al., 2016).

## Layout

| Path | What |
|---|---|
| `engine.py` | Typed primitive language, program checking, model builder |
| `harness.py` | Data (TinyShakespeare bytes plus lookup, selective copying and counting), training and scoring |
| `run_experiment.py` | Proposers (LLM one shot, LLM with feedback, RL, random), fresh-seed retraining, scale runs |
| `cloud.py`, `cloud_diag.py` | Modal GPU runners (NVIDIA L40S) |
| `report_results.py`, `audit_results.py` | Build `REPORT.md` from the saved results; independent result audit |
| `proposals/` | Exact prompts, the LLM's raw outputs, and tool-use audits (zero tool calls) |
| `artifacts/` | Every training run's result JSON, plots, RL controller weights |
| `scale_diag/` | 10M learning-rate diagnosis and the three-seed 10M rerun |
| `original_primnas.py` | The earlier single-task RL search this extends |

## Reproduce

```bash
pip install -r requirements.txt
python -m unittest test_engine test_protocol   # CPU checks
python run_experiment.py                        # full run: needs a Modal account and the Codex CLI
python report_results.py                        # rebuild REPORT.md from artifacts/
```

The LLM was GPT-6 Astra, called through `codex exec -m gpt-6-astra -s read-only` from an empty working directory with instructions not to use tools; `proposals/*.audit.json` records zero tool calls. Training ran on Modal L40S GPUs in FP32.

## Credits

The idea extends weight-space programming (Rikiya Takehi, https://rikiyat.github.io/blog/weight-space-programming/) and cmpnd's dspy-wsp, from LLM-written weights to LLM-written architectures. TinyShakespeare is from Andrej Karpathy's char-rnn.

## License

MIT
