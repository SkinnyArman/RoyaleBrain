"""SB: the simulator benchmark. Our deck, played by a PLAYER, against held-out real pro decks.

    ./bench rules                    # the rule brain (baseline) vs 200 held-out pro decks
    ./bench models/r3.pt             # the trained model, same 200 matches
    ./bench random                   # floor: random legal plays
    ./bench models/r3.pt --vs models/r3.pt     # opponents played by a model instead of replays
    ./bench search:models/r3.pt --vs models/r3.pt   # R6: the model + decision-time search (bot/search.py)
    ./bench search:models/r3.pt --vs sample:models/r3.pt   # opponent samples its moves (search can't foresee them)
    ./bench stoch:models/rl1.pt --vs models/r3.pt    # the player SAMPLES play/card/tile as RL trains it (#43)
    ./bench models/r3.pt --matches 50 --video 3   # also render the first 3 matches to sims/

Levels: by default EVERY card and tower on both sides is level 14 (EQUAL_LEVEL), so the benchmark
measures how well a player plays, not whose cards are higher (owner, 2026-11-13). --real-levels
uses ours (bot/sim.OUR_LEVELS) vs the pro's real ones instead.

Every run plays the SAME matches (same opponent decks, levels, seeds, our deck order), so two players'
numbers compare directly, match by match. Results: runs/bench/<time>_<player>.json + a summary line.

Opponents (--vs):
  replay  (default) the pro's real moves from that held-out match, replayed at their time and spot
          (rotated to the red side). Fixed and reproducible, but blind: it does not react to us.
  random  random legal plays (sanity check)
  <.pt>   a model checkpoint plays the opponent's deck (reacts, but is only as good as that model)

Players see the board the way they would on the phone:
  model   the same observation as training (tools/build_dataset.observe): our units, enemy units with
          ids, hand, elixir, the PUBLIC enemy-elixir count, cards seen. It plays when the gate logit
          is above --gate (see GATE), its best card if affordable, at its best LEGAL tile (the engine's
          check_deploy masks illegal tiles).
  rules   bot/brain.Brain unchanged, fed from the sim instead of the screen: every unit as a track in
          screen pixels (PERFECT vision: all units seen, all enemy cards known, our troops visible),
          the same public enemy-elixir count, towers. Its pixel spot is mapped back to tiles.
"""
import argparse
import json
import math
import random
import signal
import subprocess
import sys
import time
from multiprocessing import Pool, Value
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import royalesim

from bot.opponent import Opponent
from bot.sim import ENGINE_NAME, H_TILES, OUR_DECK, OUR_LEVELS, TICKS_PER_S, TILE, W_TILES, Sim, to_px, to_tile
from tools.build_dataset import ABILITY_SLOT, ElixirCount, Mapper, ability_button

ROOT = Path(__file__).resolve().parent.parent
SRC, OUT = ROOT / "datasets" / "il_replay", ROOT / "runs" / "bench"
STEP = 5                       # ticks per loop (0.25 s); replay opponents act at this resolution
THINK = 10                     # model/rule players decide every 10 ticks (0.5 s), like the live bot
END_TICK = 5 * 60 * TICKS_PER_S + 100     # 3:00 + 2:00 overtime
OUR_TOWER_LEVEL = 14
EQUAL_LEVEL = 14                                     # default: both sides' cards and towers at this level
MIN_REAL_TICKS = 3 * 60 * TICKS_PER_S - 100          # benchmark matches: the real one lasted ~3:00+
# GATE: play when the gate logit is above this. Measured 2026-11-12 (r3 at 4k steps): at 0 the model
# plays ~24 cards in 2:36, the pros' rate (~26 per 3:00); at ln(15) = 2.7 (a prior correction for the
# 0.5 s decision rate vs the dataset's wait sampling) it never played. Tune with --gate.
GATE = 0.0
OK = royalesim.DEPLOY_REASONS.index("OK")


class Match:
    """Shared, public per-match facts the players may use: cards each side has SEEN the other play,
    elixir each side has publicly spent (for the enemy-elixir count)."""
    def __init__(self):
        self.seen, self.count = [set(), set()], [ElixirCount(), ElixirCount()]
        self.cycle = [Opponent(), Opponent()]     # each side's plays as the other side tracks them

    def enemy_elixir(self, tick, side):
        return self.count[1 - side].value(tick) / 1000


# ---------------------------------------------------------------- players
class RandomPlayer:
    name = "random"

    def __init__(self, rng):
        self.rng = rng

    def act(self, sim, st, side, match):
        if st["tick"] % THINK != (side * STEP) % THINK:
            return []
        pl = st["players"][side]
        if pl["elixir_milli"] < (6.5 + 3 * self.rng.random()) * 1000:
            return []
        slots = [i for i, c in enumerate(pl["hand"]) if c is not None and c >= 0
                 and sim.cost[c] * 1000 <= pl["elixir_milli"]]
        self.rng.shuffle(slots)
        for slot in slots:
            for _ in range(8):
                x, y = self.rng.uniform(0.5, 17.5), self.rng.uniform(0.5, 31.5)
                ex, ey = int(x * TILE), int(y * TILE)
                if sim.b.check_deploy(side, slot, ex, ey) == OK:
                    return [(side, slot, ex, ey)]
        return []


class ModelPlayer:
    """The trained model, greedy (bot/search.Policy). With search=True it tries its best few moves
    in copies of the battle first (bot/search.Search, R6)."""

    _hidden = None                                    # bot.search.Hidden, built once per process (0.5 s)

    def __init__(self, path, gate=GATE, search=None, sample_seed=None, seed=0):
        """search: None, or Search options {horizon_s, score, timing} (bot/search.py)."""
        import torch
        from bot.model import RoyaleBrain
        from bot.search import Policy, Search
        torch.set_num_threads(1)
        ck = torch.load(path, map_location="cpu", weights_only=False)
        model = RoyaleBrain(ck["card_table"], d=ck["args"]["d"], layers=ck["args"]["layers"])
        model.load_state_dict(ck["model"])
        model.eval()
        rng = np.random.default_rng(sample_seed) if sample_seed is not None else None
        self.policy = Policy(model, Sim().cost, gate, rng)
        search = dict(search) if search is not None else None
        honest = search.pop("honest", False) if search else False
        self.search = Search(self.policy, **search) if search is not None else None
        if honest:
            from bot.search import Hidden
            if ModelPlayer._hidden is None:
                ModelPlayer._hidden = Hidden(Sim())
            self.rng = random.Random(seed)                # guesses for the opponent's unseen cards
        self.honest = honest
        self.name = ("search_" if search else "sample_" if rng is not None else "") + Path(path).stem

    def act(self, sim, st, side, match):
        if st["tick"] % THINK != (side * STEP) % THINK:
            return []
        if self.search:
            t0 = time.perf_counter()
            try:
                hidden = (ModelPlayer._hidden, match.cycle[1 - side], self.rng) if self.honest else None
                c = self.search.choose(sim.b, st, side, match.seen, match.count, hidden)
                self.search.ms += 1000 * (time.perf_counter() - t0)
                self.search.calls += 1
                return [c] if c else []
            except ValueError:
                # RoyaleSim 0.1.51 cannot reload some snapshots with a Bowler on the board ("snapshot
                # entity tables are inconsistent", ~0.2% of decisions, #29): play the plain model's move
                self.search.fallbacks += 1
        out = self.policy.forward([(st, side, match.seen[side], match.count[1 - side])])
        c = self.policy.greedy(sim.b, st, side, out, 0)
        return [c] if c else []


class StochPlayer:
    """A model SAMPLING its moves the way RL trains it (tools/rl.Learner): play now? -> which card ->
    one of that card's 8 best legal tiles, every 0.5 s. Seeded by the match index: reproducible."""

    def __init__(self, path, seed):
        import torch
        from tools.rl import Learner, load
        torch.set_num_threads(1)
        model = load(path)[0]
        self.learner = Learner(model, Sim().cost, np.random.default_rng(seed), hidden=False)
        self.name = "stoch_" + Path(path).stem

    def act(self, sim, st, side, match):
        assert side == 0, "the sampling player plays blue"
        if st["tick"] % THINK != 0:
            return []
        cmds, _ = self.learner.act([(sim.b, st, match)])
        return [cmds[0]] if cmds[0] else []


class ReplayPlayer:
    """Replays one side of a real match: each play at its tick (held up to 3 s for the card/elixir),
    at its spot rotated into `side`'s half. When the real match's moves run out (our match went
    longer), it plays randomly instead of standing idle."""
    HOLD = 60

    def __init__(self, payload, pro_side, mapper, rng):
        self.fallback = RandomPlayer(rng)
        self.events = sorted([e for e in payload["events"] if e["side"] == pro_side
                              and e["kind"] in ("play_card", "activate_ability")], key=lambda e: e["replay_tick_20hz"])
        self.flip = pro_side == "team"                        # the pro was blue in the replay, is red here
        self.mapper, self.i, self.pending, self.name = mapper, 0, [], "replay"

    def act(self, sim, st, side, match):
        tick, out, keep = st["tick"], [], []
        if self.i == len(self.events) and not self.pending:
            return self.fallback.act(sim, st, side, match)
        while self.i < len(self.events) and self.events[self.i]["replay_tick_20hz"] <= tick:
            self.pending.append((self.events[self.i], tick))
            self.i += 1
        pl = st["players"][side]
        for ev, t0 in self.pending:
            if ev["kind"] == "activate_ability":
                k = ability_button(self.mapper, pl, ev)
                if k is not None:
                    out.append((side, ABILITY_SLOT + k, 0, 0))
                elif tick - t0 < self.HOLD:
                    keep.append((ev, t0))
                continue
            cid, _ = self.mapper(ev["card_key"])
            c = ev["coordinates"]["native_world_units"]
            x, y = c["x"] * 18, c["y"] * 18
            if self.flip:
                x, y = W_TILES * TILE - x, H_TILES * TILE - y
            if cid in pl["hand"] and not any(o[1] == pl["hand"].index(cid) for o in out):
                out.append((side, pl["hand"].index(cid), x, y))
            elif tick - t0 < self.HOLD:
                keep.append((ev, t0))
        self.pending = keep
        return out[:1] + [o for o in out[1:] if o[1] >= ABILITY_SLOT]     # one card per step (+ ability)


class RulePlayer:
    """bot/brain.Brain on the sim (blue side only: the brain's screen has us at the bottom)."""
    name = "rules"

    def __init__(self, sim):
        from bot import tracker as trk
        from bot.brain import Brain
        from bot.opponent import Opponent
        self.trk, self.opp = trk, Opponent()
        self.brain = Brain(opponent=self.opp)
        self.own = trk.OwnDeploys()
        self.key = {sim.card_id(k)[0]: k for k in OUR_DECK}   # our card ids -> our keys
        self.enemy_key = {v: k for k, v in ENGINE_NAME.items() if not k.startswith(("evo_", "hero_"))}
        self.tracks, self.allies = {}, {}                     # sim uid -> tracker.Track
        self.F = {f: i for i, f in enumerate(royalesim.ENTITY_FIELDS)}

    def _sync(self, sim, st, side, now):
        F, new = self.F, {}
        live = {0: set(), 1: set()}
        for e in st["entities"]:
            if e[F["tower_slot"]] >= 0 or e[F["hp"]] <= 0:
                continue
            uid, team = e[F["uid"]], e[F["team"]]
            px, py = to_px(e[F["x"]] / TILE, e[F["y"]] / TILE)
            p = (px, py, max(40.0, 2 * 58.2 * e[F["radius"]] / TILE), e[F["hp"]] / max(1, e[F["max_hp"]]))
            store = self.allies if team == side else self.tracks
            live[team == side].add(uid)
            if uid in store:
                store[uid].update(p, now)
                continue
            t = self.trk.Track(p, now)
            name = sim.name(e[F["card_id"]])
            if team == side:
                t.label = self.key.get(e[F["card_id"]])
            else:
                t.card = self.enemy_key.get(name)
                new.setdefault(e[F["card_id"]], []).append(t)
            store[uid] = t
        for store, ids in ((self.tracks, live[False]), (self.allies, live[True])):
            for uid in [u for u in store if u not in ids]:
                del store[uid]
        return list(new.values())

    def act(self, sim, st, side, match):
        assert side == 0, "the rule brain plays blue (bottom of its screen)"
        tick = st["tick"]
        if tick % THINK != 0:
            return []
        now = tick / TICKS_PER_S
        plays = self._sync(sim, st, side, now)
        for g in plays:
            self.opp.played(g[0].card)
        enemies, allies = list(self.tracks.values()), list(self.allies.values())
        self.own.advance(now, enemies, allies)
        pl = st["players"][side]
        names = ("king", "left", "right")
        towers = {f"{who}_{names[k]}": hp / max(1, mx)
                  for who, team in (("our", side), ("enemy", 1 - side))
                  for k, (hp, mx) in enumerate(zip(st["players"][team]["tower_hp"], st["players"][team]["tower_max_hp"]))
                  if k > 0}
        self.trk.set_alive(towers)
        hand = [self.key.get(c) for c in pl["hand"]]
        ready = [k for k, a in enumerate(pl.get("abilities") or []) if a[0] > 0]
        act = self.brain.decide(pl["elixir_milli"] / 1000, hand, enemies, allies=allies, new_plays=plays,
                                enemy_elixir=match.enemy_elixir(tick, side), champion_ready=bool(ready),
                                towers=towers, gk_estimate=self.own.estimate("golden_knight", now),
                                own_last=self.own.last, supports=self.own.supports(now), now=now)
        if not act:
            return []
        card, slot, xy = act
        if card == "gk_ability":
            return [(side, ABILITY_SLOT + ready[0], 0, 0)] if ready else []
        self.own.played(card, xy, now)
        tx, ty = to_tile(*xy)
        return [(side, slot, int(tx * TILE), int(ty * TILE))]


def make_player(spec, seed, sim, gate=GATE, search=None):
    if spec == "random":
        return RandomPlayer(random.Random(seed))
    if spec == "rules":
        return RulePlayer(sim)
    if spec.startswith("sample:"):
        return ModelPlayer(spec.removeprefix("sample:"), gate, sample_seed=seed)
    if spec.startswith("stoch:"):
        return StochPlayer(spec.removeprefix("stoch:"), seed)
    if spec.startswith("search:"):
        return ModelPlayer(spec.removeprefix("search:"), gate, search=search or {}, seed=seed)
    return ModelPlayer(spec, gate)


# ---------------------------------------------------------------- one match
def play_match(job):
    """job: (index, payload_json, pro_side, player spec, opponent spec, gate, video path or None,
    real_levels)."""
    i, payload_json, pro_side, player_spec, vs_spec, gate, video, real_levels, search = job
    payload = json.loads(payload_json)
    sim, rng = Sim(), random.Random(i)
    mapper = Mapper(sim)
    pl = payload["battle"][pro_side]["players"][0]
    first = list(dict.fromkeys(e["card_key"].removesuffix("-ev1").removesuffix("-hero") for e in payload["events"]
                               if e["side"] == pro_side and e["kind"] == "play_card"))
    base = lambda k: k.removesuffix("-ev1").removesuffix("-hero")
    entries = sorted(pl["deck"], key=lambda d: first.index(base(d["card_key"])) if base(d["card_key"]) in first else 99)
    red = [mapper(e["card_key"]) for e in entries]
    our_keys = OUR_DECK[:]
    rng.shuffle(our_keys)                                     # our deck order varies per match (same for every player)
    blue = [sim.card_id(k) for k in our_keys]
    sim.b.reset(seed=i, decks=[[c for c, _ in blue], [c for c, _ in red]], shuffle=0, start_tick=0,
                elixir_milli=[5000, 5000], tower_hp=None, spawns=[],
                forms=[[f for _, f in blue], [f for _, f in red]],
                levels=[[OUR_LEVELS.get(k, 14) for k in our_keys], [e["level"] for e in entries]] if real_levels
                else [[EQUAL_LEVEL] * 8, [EQUAL_LEVEL] * 8],
                tower_levels=[OUR_TOWER_LEVEL, pl["tower_card"]["level"]] if real_levels else [EQUAL_LEVEL] * 2)
    ours = make_player(player_spec, i, sim, gate, search)
    if vs_spec == "replay":
        theirs = ReplayPlayer(payload, pro_side, mapper, random.Random(i + 10**6))
    else:
        theirs = make_player(vs_spec, i + 10**6, sim, gate)
    match = Match()
    plays, rejected = [0, 0], [0, 0]
    frames = None
    if video:
        from tools import sim_watch
        frames = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                                   "-s", "468x902", "-r", "20", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                                   str(video)], stdin=subprocess.PIPE)
        log = []
    st = sim.state()
    while not st["game_over"] and st["tick"] < END_TICK:
        cmds = ours.act(sim, st, 0, match) + theirs.act(sim, st, 1, match)
        hand = [p["hand"] for p in st["players"]]
        res = sim.b.step(cmds, 1) if cmds else []
        for c, r in zip(cmds, res):
            side, slot = c[0], c[1]
            if r[1] != OK:
                rejected[side] += 1
                continue
            plays[side] += 1
            if slot < ABILITY_SLOT:
                cid = hand[side][slot]
                match.seen[1 - side].add(cid)
                match.count[side].spend(st["tick"], 1000 * sim.cost[cid])
                match.cycle[side].played(cid)
                if frames:
                    log.append(f"{'blue' if side == 0 else 'red'}: {sim.name(cid)}")
            else:
                match.count[side].spend(st["tick"], 1000)     # ability presses cost ~1 elixir (GK); public estimate
        n = STEP - (1 if cmds else 0)
        if frames:
            for _ in range(n):
                sim.step(1)
                frames.stdin.write(sim_watch.draw(sim, sim.state(), log).tobytes())
        elif n:
            sim.step(n)
        st = sim.state()
    if frames:
        frames.stdin.close()
        frames.wait()
    P = st["players"]
    lost = lambda team: sum(1 - h / max(1, m) for h, m in zip(P[team]["tower_hp"], P[team]["tower_max_hp"])) / 3
    srch = getattr(ours, "search", None)
    return dict(i=i, search_ms=round(srch.ms / max(1, srch.calls), 1) if srch else None,
                search_fallbacks=srch.fallbacks if srch else None, deck=[sim.name(c) for c, _ in red], winner=st["winner"], crowns=[P[0]["crowns"], P[1]["crowns"]],
                dmg_dealt=round(lost(1), 4), dmg_taken=round(lost(0), 4), plays=plays, rejected=rejected,
                seconds=st["tick"] / TICKS_PER_S)


# ---------------------------------------------------------------- the benchmark set
def held_out(n):
    """held_out_scan(n), cached in datasets/bench_heldout_<n>.json (~10 MB instead of the 787 MB of
    replays: what a VM needs to run the scoreboard, docs/vm.md)."""
    cache = ROOT / "datasets" / f"bench_heldout_{n}.json"
    if cache.exists():
        return [tuple(g) for g in json.loads(cache.read_text())]
    out = held_out_scan(n)
    cache.write_text(json.dumps(out))
    return out


def held_out_scan(n):
    """The first n held-out matches (replay id % 50 == 0, never trained on) whose cards all load and
    that lasted 3 minutes or more (so a replayed opponent has moves for the whole regular time; a
    real 3-crown at 1:40 would leave it idle after that), alternating which side's deck we face.
    Same list every run."""
    sim = Sim()
    mapper = Mapper(sim)
    out = []
    for f in sorted(SRC.glob("part-*.parquet")):
        # batches of 50 rows: row 0 of each is a held-out one (shard * 10000 + r, r % 50 == 0).
        # Never the whole shard at once: its payload column is hundreds of MB (it pushed training into swap).
        for batch in pq.ParquetFile(f).iter_batches(batch_size=50, columns=["payload_json"]):
            payload_json = batch.column(0)[0].as_py()
            payload = json.loads(payload_json)
            pro_side = ("team", "opponent")[len(out) % 2]
            if max((e["replay_tick_20hz"] for e in payload["events"]), default=0) < MIN_REAL_TICKS:
                continue
            pl = payload["battle"][pro_side]["players"][0]
            if any(mapper(d["card_key"])[0] is None for d in pl["deck"]):
                continue
            if (pl.get("tower_card") or {}).get("level", 0) < 1 or any(d.get("level", 0) < 1 for d in pl["deck"]):
                continue                                      # level missing in the replay (engine refuses 0)
            out.append((payload_json, pro_side))
            if len(out) == n:
                return out
    return out


def _init(counter):
    global _counter
    _counter = counter
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def _run(job):
    r = play_match(job)
    with _counter.get_lock():
        _counter.value += 1
    return r


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    c = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    return mid - c, mid + c


def main():
    signal.signal(signal.SIGINT, signal.default_int_handler)
    ap = argparse.ArgumentParser()
    ap.add_argument("player", help="rules | random | path to a model checkpoint (.pt)")
    ap.add_argument("--vs", default="replay", help="replay (default) | random | path to a model checkpoint")
    ap.add_argument("--matches", type=int, default=200)
    ap.add_argument("--workers", type=int, default=2, help="parallel matches (8 GB Mac: keep low while training)")
    ap.add_argument("--gate", type=float, default=GATE, help="model players: play when the gate logit is above this")
    ap.add_argument("--video", type=int, default=0, help="also render the first N matches to sims/")
    ap.add_argument("--horizon", type=float, default=6.0, help="search: seconds each candidate is played forward")
    ap.add_argument("--score", default="value", choices=("value", "outcome"), help="search: how a future is scored (bot/search.py)")
    ap.add_argument("--timing", default="search", choices=("search", "model"), help="search: who decides WHEN to play")
    ap.add_argument("--honest", action="store_true",
                    help="search: the copies hold only what we could know (opponent elixir counted, hand tracked)")
    ap.add_argument("--real-levels", action="store_true", help=f"our real levels vs the pro's (default: all at {EQUAL_LEVEL})")
    a = ap.parse_args()
    for spec in (a.player, a.vs):
        if spec not in ("rules", "random", "replay") and not Path(spec.split(":")[-1]).exists():
            raise SystemExit(f"{spec}: no such checkpoint")
    if a.vs == "rules":
        raise SystemExit("the rule brain only plays our deck: use it as the player, not --vs")
    print(f"loading {a.matches} held-out matches...", flush=True)
    games = held_out(a.matches)
    searching = a.player.startswith("search:")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    label = (("search_" if searching else "stoch_" if a.player.startswith("stoch:") else "") + Path(a.player).stem
             + (f"_{a.score}_{a.timing}_{a.horizon:g}s" + ("_honest" if a.honest else "") if searching else "") + ("_real" if a.real_levels else ""))
    jobs, sopts = [], dict(horizon_s=a.horizon, score=a.score, timing=a.timing, honest=a.honest)
    for i, (pj, side) in enumerate(games):
        video = ROOT / "sims" / f"bench_{stamp}_{label}_{i}.mp4" if i < a.video else None
        if video:
            video.parent.mkdir(exist_ok=True)
        jobs.append((i, pj, side, a.player, a.vs, a.gate, video, a.real_levels, sopts))
    counter, results, t0 = Value("q", 0), [], time.time()
    tty = sys.stdout.isatty()
    pool = Pool(a.workers, initializer=_init, initargs=(counter,))
    try:
        pending = [pool.apply_async(_run, (j,), callback=results.append) for j in jobs]
        pool.close()
        last = 0.0
        while not all(p.ready() for p in pending):
            time.sleep(0.5)
            done = counter.value
            wins = sum(r["winner"] == 0 for r in results)
            el = time.time() - t0
            eta = (len(jobs) - done) * el / done if done else float("inf")
            line = (f"[{'#' * int(30 * done / len(jobs)):<30}] {done}/{len(jobs)} matches  "
                    f"won {wins}/{len(results)}  elapsed {_hms(el)}  ETA {_hms(eta)}")
            if tty:
                print("\r\033[K" + line, end="", flush=True)
            elif time.time() - last > 10:
                print(line, flush=True)
                last = time.time()
        for p in pending:
            p.get()
    except KeyboardInterrupt:
        pool.terminate()
        print("\nstopped: nothing saved (a benchmark is only comparable when complete)")
        return
    pool.join()
    if tty:
        print()
    results.sort(key=lambda r: r["i"])
    n = len(results)
    w = sum(r["winner"] == 0 for r in results)
    d = sum(r["winner"] not in (0, 1) for r in results)
    lo, hi = wilson(w, n)
    mean = lambda k: sum(r[k] for r in results) / max(1, n)
    summary = dict(player=a.player, vs=a.vs, search=sopts if searching else None, matches=n, wins=w, draws=d, losses=n - w - d,
                   win_rate=round(w / max(1, n), 4), win_ci95=[round(lo, 3), round(hi, 3)],
                   crowns_for=round(sum(r["crowns"][0] for r in results) / max(1, n), 3),
                   crowns_against=round(sum(r["crowns"][1] for r in results) / max(1, n), 3),
                   tower_dmg_dealt=round(mean("dmg_dealt"), 4), tower_dmg_taken=round(mean("dmg_taken"), 4),
                   plays=round(sum(r["plays"][0] for r in results) / max(1, n), 1),
                   rejected=round(sum(r["rejected"][0] for r in results) / max(1, n), 1),
                   gate=a.gate, levels="real" if a.real_levels else f"all {EQUAL_LEVEL}",
                   search_ms=round(mean("search_ms"), 1) if results[0]["search_ms"] is not None else None,
                   search_fallbacks=sum(r["search_fallbacks"] for r in results) if results[0]["search_ms"] is not None else None, minutes=round((time.time() - t0) / 60, 1))
    OUT.mkdir(parents=True, exist_ok=True)
    vs = ("sample_" if a.vs.startswith("sample:") else "") + Path(a.vs.split(":")[-1]).stem
    path = OUT / f"{stamp}_{label}_vs_{vs}.json"
    path.write_text(json.dumps(dict(summary=summary, matches=results), indent=1))
    print(f"{label} vs {vs}: won {w}/{n} = {w / max(1, n):.1%} (95% range {lo:.0%}-{hi:.0%}), "
          f"draws {d}  crowns {summary['crowns_for']:.2f}-{summary['crowns_against']:.2f}  "
          f"tower damage dealt {summary['tower_dmg_dealt']:.0%} taken {summary['tower_dmg_taken']:.0%}  "
          f"plays/match {summary['plays']}  rejected {summary['rejected']}")
    print(f"saved {path.relative_to(ROOT)}")


def _hms(s):
    if s == float("inf"):
        return "?"
    s = int(s)
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}"


if __name__ == "__main__":
    main()
