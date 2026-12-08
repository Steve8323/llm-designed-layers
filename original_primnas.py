"""Architecture search from first-principles primitives.

Degree-0 primitives (multiply, add, exp, max/relu, divide/normalize, causal sum over
tokens, outer product over tokens, argmax discretization, learned linear map) are
composed into a program by an RL controller (REINFORCE). Each program is trained from
scratch on associative recall, a task that needs content-based lookup. Reward = held-out
accuracy. A uniform random search with the same budget is the control.
"""
import math, random, json, sys, time, os
import torch, torch.nn as nn, torch.nn.functional as F

OPS = ['lin', 'add', 'mul', 'exp', 'relu', 'norm', 'cummean', 'score', 'apply', 'hardmax']
UNARY = {'lin', 'exp', 'relu', 'norm', 'cummean', 'hardmax'}
L = 7                     # instructions per program
NK, NV, NPAIR = 32, 16, 16  # keys, values, pairs per sequence
VOCAB = NK * NV + NK      # pair tokens + query tokens
D = int(os.environ.get("D", 32))

# ---------------- type rules ----------------
def arg_a_ok(op, t, last):
    if op in ('lin', 'cummean', 'score'): return t == 'T'
    if op in ('apply', 'hardmax'): return t == 'P'
    return t == 'T' if last else True          # add/mul/exp/relu/norm keep type

def arg_b_ok(op, ta, tb):
    if op in ('add', 'mul'): return tb == ta
    if op == 'score': return tb == 'T'
    if op == 'apply': return tb == 'T'
    return False

def out_type(op, ta):
    if op in ('lin', 'cummean', 'apply'): return 'T'
    if op in ('score', 'hardmax'): return 'P'
    return ta

def op_ok(op, types, last):
    if not any(arg_a_ok(op, t, last) for t in types): return False
    if op in UNARY: return True
    return any(arg_a_ok(op, ta, last) and any(arg_b_ok(op, ta, tb) for tb in types) for ta in types)

# ---------------- data ----------------
def batch(B, g):
    keys = torch.stack([torch.randperm(NK, generator=g)[:NPAIR] for _ in range(B)])
    vals = torch.randint(0, NV, (B, NPAIR), generator=g)
    q = torch.randint(0, NPAIR, (B,), generator=g)
    toks = keys * NV + vals
    qtok = NK * NV + keys[torch.arange(B), q]
    x = torch.cat([toks, qtok[:, None]], 1)
    y = vals[torch.arange(B), q]
    return x, y

# ---------------- program -> model ----------------
class Prog(nn.Module):
    def __init__(self, prog):
        super().__init__()
        self.prog = prog
        self.emb = nn.Embedding(VOCAB, D)
        self.lins = nn.ModuleDict({str(i): nn.Linear(D, D) for i, (op, a, b) in enumerate(prog) if op == 'lin'})
        self.out = nn.Linear(D, NV)

    def forward(self, x):
        T = x.shape[1]
        mask = torch.tril(torch.ones(T, T))
        r = [self.emb(x)]; types = ['T']
        for i, (op, a, b) in enumerate(self.prog):
            A = r[a]; Bv = r[b] if b >= 0 else None
            isP = types[a] == 'P'
            if op == 'lin': z = self.lins[str(i)](A)
            elif op == 'add': z = A + Bv
            elif op == 'mul': z = A * Bv
            elif op == 'exp':
                if isP and os.environ.get('STABLE'): z = torch.exp(A.masked_fill(mask == 0, -1e9) - A.masked_fill(mask == 0, -1e9).amax(-1, keepdim=True))
                else: z = torch.exp(A.clamp(max=20))
            elif op == 'relu': z = F.relu(A)
            elif op == 'norm':
                z = A / (A.abs().sum(-1, keepdim=True) + 1e-6) if isP else F.layer_norm(A, (D,))
            elif op == 'cummean':
                z = A.cumsum(1) / torch.arange(1, T + 1).view(1, T, 1)
            elif op == 'score': z = A @ Bv.transpose(1, 2) / math.sqrt(D)
            elif op == 'apply': z = A @ Bv
            elif op == 'hardmax':
                hard = F.one_hot(A.masked_fill(mask == 0, -1e9).argmax(-1), T).float()
                z = hard + A - A.detach()           # straight-through discretization
            types.append(out_type(op, types[a]))
            if types[-1] == 'P': z = z * mask
            r.append(z)
        h = r[0] + r[-1]
        return self.out(F.layer_norm(h[:, -1], (D,)))

def evaluate(prog, steps=600, seed=0):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    m = Prog(prog)
    opt = torch.optim.Adam(m.parameters(), lr=float(os.environ.get("LR", 3e-3)))
    try:
        for _ in range(steps):
            x, y = batch(128, g)
            loss = F.cross_entropy(m(x), y)
            if not torch.isfinite(loss): return 0.0
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        with torch.no_grad():
            x, y = batch(2048, torch.Generator().manual_seed(10_000 + seed))
            return (m(x).argmax(-1) == y).float().mean().item()
    except Exception:
        return 0.0

# ---------------- controller ----------------
class Controller(nn.Module):
    def __init__(self, h=64):
        super().__init__()
        R = L + 1
        self.cell = nn.GRUCell(h, h)
        self.h0 = nn.Parameter(torch.zeros(1, h)); self.start = nn.Parameter(torch.zeros(1, h))
        self.op_emb = nn.Embedding(len(OPS), h); self.reg_emb = nn.Embedding(R, h)
        self.op_head = nn.Linear(h, len(OPS)); self.a_head = nn.Linear(h, R); self.b_head = nn.Linear(h, R)

    def sample(self, uniform=False):
        h = self.h0; inp = self.start; types = ['T']; prog = []; lp = 0.; ent = 0.
        def pick(logits, ok):
            nonlocal lp, ent
            m = torch.tensor(ok)
            logits = torch.zeros_like(logits) if uniform else logits
            d = torch.distributions.Categorical(logits=logits.masked_fill(~m, -1e9))
            c = d.sample(); lp = lp + d.log_prob(c); ent = ent + d.entropy()
            return c.item()
        for i in range(L):
            last = i == L - 1
            h = self.cell(inp, h)
            op = OPS[pick(self.op_head(h)[0], [op_ok(o, types, last) for o in OPS])]
            h = self.cell(self.op_emb(torch.tensor([OPS.index(op)])), h)
            okA = [j < len(types) and arg_a_ok(op, types[j], last) and
                   (op in UNARY or any(arg_b_ok(op, types[j], tb) for tb in types)) for j in range(L + 1)]
            a = pick(self.a_head(h)[0], okA)
            b = -1
            if op not in UNARY:
                h = self.cell(self.reg_emb(torch.tensor([a])), h)
                b = pick(self.b_head(h)[0], [j < len(types) and arg_b_ok(op, types[a], types[j]) for j in range(L + 1)])
            prog.append((op, a, b)); types.append(out_type(op, types[a]))
            inp = self.reg_emb(torch.tensor([min(len(types) - 1, L)]))
        return tuple(prog), lp, ent

def live(prog):
    """Only instructions that feed the output (for readable reports)."""
    need = {len(prog)}; keep = []
    for i in range(len(prog), 0, -1):
        if i in need:
            op, a, b = prog[i - 1]; keep.append(i); need |= {a} | ({b} if b >= 0 else set())
    return [f"r{i}={prog[i-1][0]}(r{prog[i-1][1]}" + (f",r{prog[i-1][2]})" if prog[i-1][2] >= 0 else ")") for i in sorted(keep)]

def search(mode, iters, bs, workers, out):
    import multiprocessing as mp
    torch.manual_seed(1 if mode == 'rl' else 2)
    ctl = Controller(); opt = torch.optim.Adam(ctl.parameters(), lr=float(os.environ.get("LR", 3e-3)))
    cache, log = {}, []
    pool = mp.get_context('spawn').Pool(workers)
    best = (0, None)
    for it in range(iters):
        samples = [ctl.sample(uniform=(mode == 'random')) for _ in range(bs)]
        new = list({p for p, _, _ in samples if p not in cache})
        for p, r in zip(new, pool.map(evaluate, new)): cache[p] = r
        R = torch.tensor([cache[p] for p, _, _ in samples])
        for p, _, _ in samples:
            if cache[p] > best[0]: best = (cache[p], p)
        if mode == 'rl':
            adv = (R - (R.sum() - R) / (bs - 1))      # leave-one-out baseline
            loss = -sum(a * lp for a, (_, lp, _) in zip(adv, samples)) / bs \
                   - 0.01 * sum(e for _, _, e in samples) / bs
            opt.zero_grad(); loss.backward(); opt.step()
        log.append({'it': it, 'evals': len(cache), 'mean': R.mean().item(), 'max': R.max().item(), 'best': best[0]})
        print(json.dumps({**log[-1], 'best_prog': live(best[1])}), flush=True)
    top = sorted(cache.items(), key=lambda kv: -kv[1])[:15]
    json.dump({'log': log, 'top': [{'acc': r, 'prog': p, 'live': live(p)} for p, r in top],
               'n_unique': len(cache)}, open(out, 'w'), indent=1)

if __name__ == '__main__':
    if sys.argv[1] == 'hand':
        P = {
            'no_mixing (MLP-ish)': [('lin', 0, -1), ('relu', 1, -1), ('lin', 2, -1)],
            'cummean gate': [('lin', 0, -1), ('cummean', 1, -1), ('lin', 0, -1), ('mul', 2, 3), ('lin', 4, -1)],
            'softmax attention': [('lin', 0, -1), ('lin', 0, -1), ('lin', 0, -1), ('score', 1, 2), ('exp', 4, -1), ('norm', 5, -1), ('apply', 6, 3)],
            'hardmax attention': [('lin', 0, -1), ('score', 1, 0), ('hardmax', 2, -1), ('apply', 3, 0)],
        }
        for k, p in P.items():
            t = time.time(); print(k, evaluate(p), f"{time.time()-t:.1f}s", flush=True)
    else:
        search(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
