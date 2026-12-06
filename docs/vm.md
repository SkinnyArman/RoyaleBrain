# The cloud VM (long CPU jobs)

Owner, 2026-12-06: heavy CPU work (self-play RL, scoreboards) runs on a Google Cloud VM, not the Mac.
The Mac keeps the phone work (./play, labelling) and quick checks.

| What | Value |
|---|---|
| Name / zone | `cr-sim-1`, `europe-west4-a`, project `username-sweep-enck` (default network, label `app=cr-bot`) |
| Machine | `t2d-standard-8`: 8 vCPU = 8 physical AMD cores (no hyper-threads), 32 GB, 50 GB disk |
| Pricing | SPOT (much cheaper; Google may stop it at any time: termination action = STOP, the disk stays) |
| Software | Ubuntu 24.04, Python 3.12, torch 2.15.0+cpu, royalesim 0.1.51 (same pins as the Mac) |
| Not ours | `sweep-hunter`, `sweep-scout` (owner's other project, same billing): never touch |

Limits (2026-12-06): `CPUS_ALL_REGIONS` 12 (the sweep VMs use 2: one 8-core VM fits), GPUs 0 (a GPU
needs a quota request, which needs a paid / upgraded account). Credit: ~250 EUR shared with the sweep VMs.

Checked: the VM reproduces the scoreboard exactly (r3 vs r3 = 105/200 = 52.5%, as on the Mac, #28)
in 1.5 min with 8 workers.

## Commands (from the Mac)

```bash
./vm start | stop        # power (STOP it when no job runs: then only the disk costs)
./vm push                # code + models/r3.pt + datasets/rl_decks.json + datasets/bench_heldout_200.json
./vm rl                  # ./rl as a systemd service: survives logout; resumes by itself at boot
./vm log                 # follow runs/rl/rl1.log
./vm status              # power state + ./rl --status
./vm rl-stop             # stop safely (SIGINT = Ctrl+C) and don't restart at boot
./vm pull                # models/rl*.pt + histories, runs/rl/, runs/bench/ back to the Mac
./vm ssh [cmd]
```

After a spot preemption the VM is STOPPED: `./vm start` and the service continues the run from its
last iteration (tools/rl.py saves after every one).

The VM does not need the 787 MB of replays: the scoreboard's 200 held-out matches are cached in
`datasets/bench_heldout_200.json` and the RL opponents' decks in `datasets/rl_decks.json` (both
built on the Mac from datasets/il_replay, git-ignored).
