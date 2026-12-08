# Architecture-space programming: brief for Astra (2026-11-15)

You are the engineer and coordinator for this experiment. Work in ``.
Run it end to end, then write `REPORT.md` with results. Do not stop to ask questions.

## Idea
Rikiya Takehi's "weight-space programming" post (https://rikiyat.github.io/blog/weight-space-programming/)
showed a frontier LLM writing working network weights by pure reasoning (no tools, no training feedback),
and cmpnd's dspy-wsp (https://www.cmpnd.ai/blog/weight-space-programming-dspy.html) turned it into an
optimizer loop with a small forward-pass budget. Apply the same idea one level up: the LLM does not write
weights; it writes the ARCHITECTURE from first-principles primitives, and gradient descent fills the weights.
Question: does LLM reasoning find better architectures than RL / random search at far fewer evaluations,
and do recursive rounds (LLM sees its own measured results, proposes again) keep improving?

## Starting point (read first)
`../primnas.py` and `../REPORT.md`: typed program DSL over degree-0 primitives
(lin, add, mul, exp, relu, norm, cummean, score, apply, hardmax), REINFORCE controller, random search,
toy associative recall. RL found polynomial (product-of-scores) attention beating softmax there, but that
task saturates (RL best reaches 1.0), so it is too easy for this comparison.

## What to build
1. Extend the DSL (copy into this directory; do not break the original): multi-layer programs (a block
   program repeated N layers with residual), keep primitives degree-0 (you may add sub, square, sigmoid,
   causal decay/scan if you justify them as primitives). Keep a parameter-count budget matched across
   candidates (reject or scale candidates over budget) so wins are not bought with parameters.
2. A harder reward that does not saturate: e.g. a small char-level or byte-level language-modeling loss
   on a real text corpus (TinyShakespeare or similar public-domain text) plus a harder synthetic suite
   (multi-query associative recall with more pairs, selective copying, counting). Report each part.
   Held-out data only for scoring.
3. Proposer conditions, SAME evaluation budget E (pick E ~ 48-96 trained candidates; state it):
   a. Astra zero-shot: one call to `codex exec -m gpt-6-astra -s read-only`, prompt contains the DSL spec,
      task description and budget, asks for K programs reasoned from first principles. No results shown.
      Instruct it not to run code; log the JSON events (`--json`) and report whether it executed anything.
   b. Astra recursive: R rounds; each round shows all prior programs with measured scores and asks for
      the next K. Same total E.
   c. RL controller (existing REINFORCE) at E, and at ~20-30x E.
   d. Random search at E and ~20-30x E.
   e. Hand baselines: softmax attention (1 and multi-head), linear/Based-style attention, a gated
      recurrence (Mamba/GLA-like) if expressible, MLP-only.
   For each Astra proposal, ask it to name the nearest known published design. Rediscovering known
   designs (polynomial attention, Based, GLA) is recall, not discovery; separate those in the report.
4. Validation: re-train every condition's top 3 on fresh seeds (3 seeds), report mean +- spread.
5. Scale-transfer check (the decisive one): retrain the top 2 of each condition plus the softmax
   baseline at 2-3 larger sizes (e.g. ~1M, ~10M, ~50M params, more tokens) on NVIDIA GPUs via Modal
   (`~/.modal.toml` is configured). Check whether the ranking at toy scale holds. Set a hard cap per
   run (timeout x GPU rate + ~1 min startup), total cap $25; report planned run, estimate, cap and
   cumulative spend in the README. Stop apps on error; shut everything down at the end.
   Small toy search can run on this Mac's CPU.

## Rules
- Only measured numbers in the README; label anything estimated. Every ratio says its direction in words.
- Do not contact any third party. No uploads other than Modal compute.
- If a step fails, diagnose and use a reasonable alternative; finish the rest and report the blocker.
- When done, append a short dated summary (results + paths) to
  `~/.agents/memory/project_primnas.md` (create a "2026-11-15 Astra architecture programming"
  section) and keep the README's first lines as the conclusion: did Astra beat RL/random per evaluation,
  did recursion help, did rankings survive scale.
