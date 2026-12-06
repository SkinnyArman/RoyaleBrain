"""R4: self-play reinforcement learning in RoyaleSim, starting from the imitation model (r3).

    ./rl                         start (or continue) the run models/rl1.pt; Ctrl+C stops safely
    ./rl --status                how far it is + the last scores
    .venv/bin/python -m tools.rl --name rl1 --iters 2 --games 16 --eval-every 0   # quick check

Why: imitation copies what pros did (play/wait agreement only 70%, #27) and is weakest at WHEN to
play (#40: the gate waited while a tower died). RL changes the model by what WINS in the simulator,
not by who played it (AGENTS.md: "the policy learns what wins").

One iteration:
  1. collect  worker processes play `--games` matches: the LEARNER plays our deck (blue) against a
              real pro deck from the training replays (never the benchmark's held-out ones), played
              by an opponent from the pool: r3 greedy, r3 sampling its moves, or an earlier
              snapshot of the learner. Every 0.5 s (like the phone) the learner SAMPLES its move:
                gate   play now? (Bernoulli)
                card   which hand slot / the ability button (the card head, as trained)
                tile   one of the K best LEGAL tiles for that card (softmax over those K)
              It sees what the phone sees: the same observation as training, with 50% of enemy unit
              ids and 30% of "cards seen" hidden as unknown (tools/train_model.py).
  2. update   PPO (clipped policy gradient) on those decisions. Reward: +1 win, -1 loss, 0 draw, at
              the end only (no hand-made scores). Critic = the model's own value head, read as
              2*P(win)-1, so training it on self-play results also makes it a better win predictor
              for search (roadmap: "learned value from sim self-play"). The first `--warmup`
              iterations train only the critic (the imitation value head knows pro matches, not
              these).
  3. save     models/<name>.pt (loads like r3: ./bench, ./play --model) + models/<name>.state.pt
              (optimizer, iteration: resume) + a snapshot into the opponent pool every 10 iterations.
  4. score    every `--eval-every` iterations: the SB scoreboard, 200 held-out pro decks played by
              r3 (tools/sim_bench, both sides level 14), twice: the learner greedy (r3 itself: 52.5%,
              #28) and the learner SAMPLING its moves as it trains (`stoch:`, #43).

Log for `tail -f`: runs/rl/<name>.log. History (one row per iteration): models/<name>.rl.json.
Built for CPU (the VM, docs/vm.md): workers use 1 thread each, the update uses all cores.
"""
import argparse
import json
import random
import re
import signal
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import royalesim
import torch
import torch.nn.functional as F

from bot.model import RoyaleBrain, trim
from bot.search import Policy
from bot.sim import OUR_DECK, TICKS_PER_S, TILE, W_TILES, Sim
from tools.build_dataset import ABILITY_SLOT, Mapper, observe, own_frame
from tools.sim_bench import END_TICK, EQUAL_LEVEL, OK, STEP, THINK, Match

ROOT = Path(__file__).resolve().parent.parent
MODELS, LOGS = ROOT / "models", ROOT / "runs" / "rl"
SRC = ROOT / "datasets" / "il_replay"
DECKS = ROOT / "datasets" / "rl_decks.json"
FIELDS = {f: i for i, f in enumerate(royalesim.ENTITY_FIELDS)}
K_TILES = 8                     # the learner picks among the K best legal tiles of its card
HIDE_UNIT, HIDE_SEEN = 0.5, 0.3  # phone realism, as in training (tools/train_model.py)
SNAPSHOT_EVERY = 10


# ---------------------------------------------------------------- decks
def training_decks():
    """Real pro decks from the TRAINING replays (row % 50 != 0; the benchmark uses row % 50 == 0),
    one replay in every 10, both sides, duplicates dropped. Built once (~1 min), then cached."""
    if DECKS.exists():
        return json.loads(DECKS.read_text())
    sim = Sim()
    mapper, out, keys = Mapper(sim), [], set()
    for f in sorted(SRC.glob("part-*.parquet")):
        for batch in pq.ParquetFile(f).iter_batches(batch_size=50, columns=["payload_json"]):
            col = batch.column(0)
            for r in range(5, len(col), 10):                 # never row 0 (held out)
                bt = json.loads(col[r].as_py())["battle"]
                for s in ("team", "opponent"):
                    deck = [mapper(d["card_key"]) for d in bt[s]["players"][0]["deck"]]
                    if len(deck) != 8 or any(c is None for c, _ in deck):
                        continue
                    key = tuple(sorted(deck))
                    if key not in keys:
                        keys.add(key)
                        out.append([list(p) for p in deck])
    DECKS.write_text(json.dumps(out))
    return out


# ---------------------------------------------------------------- the model as a sampling player
def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = RoyaleBrain(ck["card_table"], d=ck["args"]["d"], layers=ck["args"]["layers"])
    m.load_state_dict(ck["model"])
    m.eval()
    return m, ck


def tensors(obs, m):
    """Stacked observations -> model inputs (ids < 0 = empty)."""
    cols = [torch.from_numpy(np.stack([o[k] for o in obs]).astype(dt))
            for k, dt in enumerate((np.int64, np.float32, np.float32, np.int64, np.int64))]
    unit_ids, units, scalars, hand, seen = cols
    for v in (unit_ids, hand, seen):
        v[v < 0] = m.PAD
    unit_ids, units, seen = trim(unit_ids, units, seen, m.PAD)
    return dict(unit_ids=unit_ids, units=units, scalars=scalars, hand=hand, seen=seen)


def hide(o, rng, unk):
    """What live recognition would miss: enemy unit ids -> unknown, some 'seen' cards dropped."""
    unit_ids, units, scalars, hand, seen = (a.copy() for a in o)
    enemy = (units[:, 0] < 0.5) & (unit_ids >= 0)
    unit_ids[enemy & (rng.random(len(unit_ids)) < HIDE_UNIT)] = unk
    seen[(seen >= 0) & (rng.random(len(seen)) < HIDE_SEEN)] = -1
    return unit_ids, units, scalars, hand, seen


def legal_cells(battle, side, slot, logits, k):
    """The k best LEGAL tiles (cell index in the own frame + engine command) for this hand slot."""
    cells, cmds = [], []
    for cell in logits.argsort(descending=True).tolist():
        x, y = own_frame((cell % W_TILES) + 0.5, (cell // W_TILES) + 0.5, side)
        ex, ey = int(x * TILE), int(y * TILE)
        if battle.check_deploy(side, slot, ex, ey) == OK:
            cells.append(cell)
            cmds.append((side, slot, ex, ey))
            if len(cells) == k:
                break
    return cells, cmds


class Learner:
    """Samples gate -> card -> tile for a batch of games and records what PPO needs."""

    def __init__(self, model, cost, rng, hidden=True):
        """hidden: hide enemy ids like live recognition (training); False on the scoreboard, where
        the greedy players see every id too (tools/sim_bench.StochPlayer)."""
        self.m, self.rng, self.hidden = model, rng, hidden
        self.pol = Policy(model, cost)                     # affordable()

    @torch.no_grad()
    def act(self, games):
        """games: [(battle, state, match)]. Returns ([command or None], [record])."""
        obs = [observe(None, st, 0, mt.seen[0], mt.count[1], FIELDS) for _, st, mt in games]
        if self.hidden:
            obs = [hide(o, self.rng, self.m.UNK) for o in obs]
        enc = self.m.encode(**tensors(obs, self.m))
        p_gate = torch.sigmoid(enc["gate"]).numpy()
        card_p = torch.softmax(enc["card"], -1).numpy().astype(np.float64)
        value = (2 * torch.sigmoid(enc["value"]) - 1).numpy()
        gate = self.rng.random(len(games)) < p_gate
        slots = np.full(len(games), -1)
        for i in np.flatnonzero(gate):
            p = card_p[i] / card_p[i].sum()
            slots[i] = self.rng.choice(len(p), p=p)
        logp = np.where(gate, np.log(np.maximum(p_gate, 1e-8)), np.log(np.maximum(1 - p_gate, 1e-8)))
        logp += np.where(gate, np.log(np.maximum(card_p[np.arange(len(games)), np.maximum(slots, 0)], 1e-12)), 0)
        cmds, cands, tidx = [None] * len(games), np.full((len(games), K_TILES), -1), np.full(len(games), -1)
        need = [i for i in range(len(games)) if 0 <= slots[i] < ABILITY_SLOT
                and self.pol.affordable(games[i][1]["players"][0], slots[i]) is not None]
        if need:
            tl = self.m.tile_logits({k: enc[k][need] for k in ("g", "hand_tok")}, torch.tensor(slots[need]))
        for j, i in enumerate(need):
            cells, cc = legal_cells(games[i][0], 0, int(slots[i]), tl[j], K_TILES)
            if not cells:
                continue
            lg = tl[j][cells]
            q = torch.softmax(lg, -1).numpy().astype(np.float64)
            t = int(self.rng.choice(len(q), p=q / q.sum()))
            cands[i, :len(cells)], tidx[i], cmds[i] = cells, t, cc[t]
            logp[i] += float(torch.log_softmax(lg, -1)[t])
        for i in np.flatnonzero(slots == ABILITY_SLOT):
            got = self.pol.affordable(games[i][1]["players"][0], ABILITY_SLOT)
            if got is not None:
                cmds[i] = (0, ABILITY_SLOT + got, 0, 0)
        recs = [dict(obs=obs[i], gate=int(gate[i]), slot=int(slots[i]), cands=cands[i], tidx=int(tidx[i]),
                     logp=float(logp[i]), value=float(value[i])) for i in range(len(games))]
        return cmds, recs


# ---------------------------------------------------------------- collection (worker processes)
_W = {}


def _winit():
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    torch.set_num_threads(1)


def _opponent(spec, seed):
    """'r3' greedy, 'sample:r3' sampling card+tile, or a pool snapshot path (greedy)."""
    path = spec.removeprefix("sample:")
    if path not in _W.setdefault("models", {}):
        _W["models"][path] = load(path)[0]
    rng = np.random.default_rng(seed) if spec.startswith("sample:") else None
    return Policy(_W["models"][path], Sim().cost, 0.0, rng)


def collect(job):
    """Play len(job['games']) matches at once (one batched model call per side per 0.5 s)."""
    weights, it = job["weights"], job["iter"]
    if _W.get("learner_iter") != it:
        _W["learner"], _W["learner_iter"] = load(weights)[0], it
    sims = _W.setdefault("sims", [])
    while len(sims) < len(job["games"]):
        sims.append(Sim())
    rng = np.random.default_rng(job["seed"])
    learner = Learner(_W["learner"], sims[0].cost, rng)
    opp = _opponent(job["opponent"], job["seed"] + 1)
    envs = []
    for (seed, red), sim in zip(job["games"], sims):
        r = random.Random(seed)
        blue = [sim.card_id(k) for k in OUR_DECK]
        r.shuffle(blue)
        red = [tuple(c) for c in red]
        r.shuffle(red)
        sim.b.reset(seed=seed, decks=[[c for c, _ in blue], [c for c, _ in red]], shuffle=0, start_tick=0,
                    elixir_milli=[5000, 5000], tower_hp=None, spawns=[],
                    forms=[[f for _, f in blue], [f for _, f in red]],
                    levels=[[EQUAL_LEVEL] * 8, [EQUAL_LEVEL] * 8], tower_levels=[EQUAL_LEVEL] * 2)
        envs.append(dict(sim=sim, match=Match(), st=sim.state(), recs=[], plays=0, over=False))
    while True:
        live = [e for e in envs if not e["over"]]
        if not live:
            break
        tick = live[0]["st"]["tick"]
        cmds = {id(e): [] for e in live}
        if tick % THINK == 0:
            got, recs = learner.act([(e["sim"].b, e["st"], e["match"]) for e in live])
            for e, c, rec in zip(live, got, recs):
                e["recs"].append(rec)
                if c:
                    cmds[id(e)].append(c)
        elif tick % THINK == STEP % THINK:
            out = opp.forward([(e["st"], 1, e["match"].seen[1], e["match"].count[0]) for e in live])
            for j, e in enumerate(live):
                c = opp.greedy(e["sim"].b, e["st"], 1, out, j)
                if c:
                    cmds[id(e)].append(c)
        for e in live:
            sim, st, match, cc = e["sim"], e["st"], e["match"], cmds[id(e)]
            hand = [p["hand"] for p in st["players"]]
            res = sim.b.step(cc, 1) if cc else []
            for c, r in zip(cc, res):
                side, slot = c[0], c[1]
                if r[1] != OK:
                    continue
                e["plays"] += side == 0
                if slot < ABILITY_SLOT:
                    cid = hand[side][slot]
                    match.seen[1 - side].add(cid)
                    match.count[side].spend(st["tick"], 1000 * sim.cost[cid])
                    match.cycle[side].played(cid)
                else:
                    match.count[side].spend(st["tick"], 1000)
            n = STEP - (1 if cc else 0)
            if n:
                sim.step(n)
            e["st"] = st = sim.state()
            if st["game_over"] or st["tick"] >= END_TICK:
                e["over"] = True
    results = []
    for e in envs:
        st = e["st"]
        w = st["winner"]
        z = 1.0 if w == 0 else -1.0 if w == 1 else 0.0
        R = e["recs"]
        results.append(dict(
            reward=z, opponent=job["opponent"], plays=e["plays"], seconds=st["tick"] / TICKS_PER_S,
            crowns=[st["players"][0]["crowns"], st["players"][1]["crowns"]],
            obs=[np.stack([r["obs"][k] for r in R]) for k in range(5)],
            gate=np.array([r["gate"] for r in R], np.int8), slot=np.array([r["slot"] for r in R], np.int8),
            cands=np.stack([r["cands"] for r in R]).astype(np.int16), tidx=np.array([r["tidx"] for r in R], np.int8),
            logp=np.array([r["logp"] for r in R], np.float32), value=np.array([r["value"] for r in R], np.float32)))
    return results


# ---------------------------------------------------------------- PPO
def gae(value, z, lam):
    """Advantages for one match (reward z at the end only, no discount) + the critic's target: the
    match's real result z at every decision (Monte Carlo). With bootstrapped targets the result
    reached only the last ~30 s of a match (lam 0.95, 2026-12-06 smoke test); z trains the value
    head as a plain P(win) predictor, which search can use."""
    T = len(value)
    adv, last = np.zeros(T, np.float32), 0.0
    for t in reversed(range(T)):
        nxt = value[t + 1] if t + 1 < T else 0.0
        r = z if t == T - 1 else 0.0
        delta = r + nxt - value[t]
        last = delta + lam * last
        adv[t] = last
    return adv, np.full(T, z, np.float32)


def ppo_update(model, opt, eps, a, policy_on):
    cat = lambda k: np.concatenate([e[k] for e in eps])
    obs = [np.concatenate([e["obs"][k] for e in eps]) for k in range(5)]
    gate, slot, cands, tidx, logp_old = cat("gate"), cat("slot"), cat("cands"), cat("tidx"), cat("logp")
    adv, ret = map(np.concatenate, zip(*[gae(e["value"], e["reward"], a.lam) for e in eps]))
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    n, stats = len(gate), {}
    model.eval()                                     # no dropout: the ratio must compare like with like
    for _ in range(a.epochs):
        perm = np.random.permutation(n)
        for s in range(0, n, a.mb):
            idx = perm[s:s + a.mb]
            x = _batch(obs, idx, model)
            enc = model.encode(**x)
            g = torch.from_numpy(gate[idx].astype(np.float32))
            sl = torch.from_numpy(slot[idx].astype(np.int64))
            ti = torch.from_numpy(tidx[idx].astype(np.int64))
            cd = torch.from_numpy(cands[idx].astype(np.int64))
            lp = torch.where(g > 0, F.logsigmoid(enc["gate"]), F.logsigmoid(-enc["gate"]))
            card_lsm = torch.log_softmax(enc["card"], -1)
            played = sl >= 0
            lp = lp + torch.where(played, card_lsm.gather(1, sl.clamp(min=0).unsqueeze(1)).squeeze(1), 0.0)
            tiled = ti >= 0
            if tiled.any():
                tl = model.tile_logits(enc, sl.clamp(min=0, max=3))
                lg = tl.gather(1, cd.clamp(min=0)).masked_fill(cd < 0, -1e9)
                tlsm = torch.log_softmax(lg, -1)
                lp = lp + torch.where(tiled, tlsm.gather(1, ti.clamp(min=0).unsqueeze(1)).squeeze(1), 0.0)
                ent_t = -(tlsm.exp() * tlsm).sum(-1)[tiled].mean()
            else:
                ent_t = torch.zeros(())
            A = torch.from_numpy(adv[idx])
            ratio = torch.exp(lp - torch.from_numpy(logp_old[idx]))
            pg = -torch.min(ratio * A, ratio.clamp(1 - a.clip, 1 + a.clip) * A).mean()
            pg_ = torch.sigmoid(enc["gate"])
            ent_g = -(pg_ * torch.log(pg_ + 1e-8) + (1 - pg_) * torch.log(1 - pg_ + 1e-8)).mean()
            ent_c = -(card_lsm.exp() * card_lsm).sum(-1).mean()
            V = 2 * torch.sigmoid(enc["value"]) - 1
            vloss = F.mse_loss(V, torch.from_numpy(ret[idx]))
            ent = ent_g + ent_c + ent_t
            loss = a.vf * vloss + ((pg - a.ent * ent) if policy_on else 0.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                kl = (torch.from_numpy(logp_old[idx]) - lp).mean().item()
                clipfrac = ((ratio - 1).abs() > a.clip).float().mean().item()
            for k, v in dict(pg=pg.item(), vloss=vloss.item(), ent_gate=ent_g.item(), ent_card=ent_c.item(),
                             ent_tile=ent_t.item(), kl=kl, clipfrac=clipfrac).items():
                stats.setdefault(k, []).append(v)
    return {k: round(float(np.mean(v)), 4) for k, v in stats.items()}


def _batch(obs, idx, model):
    return tensors([tuple(o[i] for o in obs) for i in idx], model)


# ---------------------------------------------------------------- the run
def paths(name):
    return MODELS / f"{name}.pt", MODELS / f"{name}.state.pt", MODELS / f"{name}_pool", MODELS / f"{name}.rl.json"


def save_light(model, ck_args, card_table, path, extra):
    tmp = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "card_table": card_table, "args": ck_args, **extra}, tmp)
    tmp.replace(path)


def status(name):
    light, state, pool, hist = paths(name)
    if not state.exists():
        print(f"models/{name}: not started")
        return
    st = torch.load(state, map_location="cpu", weights_only=False)
    h = json.loads(hist.read_text()) if hist.exists() else []
    print(f"models/{name}: iteration {st['iter']}/{st['args']['iters']}, {st['games']:,} games, "
          f"{len(list(pool.glob('*.pt')))} pool snapshots")
    for row in h[-5:]:
        print(f"  iter {row['iter']}: " + "  ".join(f"{k} {v}" for k, v in row.items() if k != "iter"))
    ev = [r for r in h if "bench" in r]
    if ev:
        print(f"last scoreboard (iter {ev[-1]['iter']}): greedy {ev[-1]['bench']} (r3: 52.5%)  "
              f"sampling {ev[-1].get('bench_stoch', '-')}")


def bench(path, workers, log, mode=""):
    """The SB scoreboard vs r3, 200 held-out pro decks (tools/sim_bench). mode "" = the learner
    greedy (argmax, like r3 on the scoreboard); "stoch:" = sampling its moves the way it trains
    (what RL improves; r3 played that way: see docs/experiments.md #43)."""
    cmd = [sys.executable, "-m", "tools.sim_bench", mode + str(path), "--vs", str(MODELS / "r3.pt"),
           "--workers", str(workers)]
    out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True).stdout
    m = re.search(r"won (\d+)/(\d+) = ([\d.]+)%", out)
    log(out.strip().splitlines()[-2] if out.strip() else "bench: no output")
    return f"{m.group(3)}%" if m else "?"


def main():
    signal.signal(signal.SIGINT, signal.default_int_handler)
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="rl1")
    ap.add_argument("--init", default=str(MODELS / "r3.pt"), help="start a NEW run from these weights")
    ap.add_argument("--iters", type=int, default=500)
    ap.add_argument("--games", type=int, default=64, help="matches per iteration")
    ap.add_argument("--per-task", type=int, default=4, help="matches one worker plays at once (batched)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--mb", type=int, default=1024)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--lam", type=float, default=0.98)
    ap.add_argument("--vf", type=float, default=1.0)
    ap.add_argument("--ent", type=float, default=0.003)
    ap.add_argument("--warmup", type=int, default=5, help="first iterations: train the critic only")
    ap.add_argument("--eval-every", type=int, default=20, help="scoreboard every N iterations (0 = never)")
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args()
    if a.status:
        return status(a.name)
    light, state_path, pool_dir, hist_path = paths(a.name)
    LOGS.mkdir(parents=True, exist_ok=True)
    logf = open(LOGS / f"{a.name}.log", "a")

    def log(msg):
        line = time.strftime("%H:%M:%S ") + msg
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    torch.set_num_threads(max(1, a.workers))
    if state_path.exists():                          # continue the run exactly (its own settings)
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        keep = {k: getattr(a, k) for k in ("workers", "eval_every")}
        a.__dict__.update(st["args"])
        a.__dict__.update(keep)
        model, ck = load(light)
        it, games = st["iter"], st["games"]
        log(f"continuing models/{a.name}.pt at iteration {it}/{a.iters} ({games:,} games)")
    else:
        model, ck = load(a.init)
        it, games, st = 0, 0, None
        log(f"new run models/{a.name}.pt from {a.init}")
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    if st:
        opt.load_state_dict(st["optimizer"])
    hist = json.loads(hist_path.read_text()) if hist_path.exists() else []
    pool_dir.mkdir(parents=True, exist_ok=True)
    decks = training_decks()
    log(f"{len(decks):,} training decks, {a.games} matches per iteration, {a.workers} workers")
    weights = pool_dir / "current.pt"
    r3 = str(MODELS / "r3.pt")
    pool = Pool(a.workers, initializer=_winit)
    t0, it0 = time.time(), it
    try:
        while it < a.iters:
            ti = time.time()
            save_light(model, ck["args"], ck["card_table"], weights, {})
            snaps = sorted(pool_dir.glob("iter-*.pt"))
            rng = random.Random(1000 * it)
            jobs = []
            for j in range(a.games // a.per_task):
                roll = rng.random()
                opp = (r3 if roll < 0.4 or not snaps else f"sample:{r3}" if roll < 0.6
                       else str(rng.choice(snaps)))
                games_ = [(rng.randrange(2**31), rng.choice(decks)) for _ in range(a.per_task)]
                jobs.append(dict(weights=str(weights), iter=it, seed=rng.randrange(2**31), opponent=opp, games=games_))
            eps = [e for res in pool.imap_unordered(collect, jobs) for e in res]
            tc = time.time() - ti
            torch.set_num_threads(max(1, a.workers))
            stats = ppo_update(model, opt, eps, a, policy_on=it >= a.warmup)
            it += 1
            games += len(eps)
            by = {}
            for e in eps:
                k = "r3" if e["opponent"] == r3 else "sample_r3" if e["opponent"].startswith("sample:") else "pool"
                by.setdefault(k, []).append(e["reward"])
            row = dict(iter=it, games=games, **{f"win_{k}": round(float(np.mean([z > 0 for z in v])), 3)
                                                 for k, v in sorted(by.items())},
                       plays=round(float(np.mean([e["plays"] for e in eps])), 1),
                       decisions=sum(len(e["gate"]) for e in eps), collect_s=round(tc, 1),
                       update_s=round(time.time() - ti - tc, 1), **stats)
            save_light(model, ck["args"], ck["card_table"], light, {"rl": vars(a), "iter": it})
            torch.save({"optimizer": opt.state_dict(), "args": vars(a), "iter": it, "games": games},
                       state_path.with_suffix(".tmp"))
            state_path.with_suffix(".tmp").replace(state_path)
            if it % SNAPSHOT_EVERY == 0:
                save_light(model, ck["args"], ck["card_table"], pool_dir / f"iter-{it:04d}.pt", {})
            if a.eval_every and it % a.eval_every == 0:
                row["bench"] = bench(light, a.workers, log)
                row["bench_stoch"] = bench(light, a.workers, log, "stoch:")
            hist.append(row)
            hist_path.write_text(json.dumps(hist, indent=1))
            el = time.time() - t0
            eta = (a.iters - it) * el / max(1, it - it0)
            log(f"[{'#' * int(30 * it / a.iters):<30}] iter {it}/{a.iters}  "
                + "  ".join(f"{k} {v}" for k, v in row.items() if k not in ("iter",))
                + f"  ETA {int(eta // 3600)}:{int(eta // 60 % 60):02d}")
    except KeyboardInterrupt:
        pool.terminate()
        log(f"stopped at iteration {it}/{a.iters}: saved. Run the same command again to continue.")
        return
    pool.close()
    pool.join()
    log(f"done: models/{a.name}.pt")


if __name__ == "__main__":
    main()
