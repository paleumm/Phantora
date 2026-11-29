# Network model groups: a late flow rolls back only the flows it can affect

The network model (`netsim`) keeps flows in **groups** that share no links. Each group has
its own clock. A flow that arrives in a group's past rolls back that group only.
`PHANTORA_NETSIM_GROUPS=0` restores the single group (one clock for the whole cluster).

## Why

The server drains its event queue whenever a rank waits, so the network model runs ahead
of ranks that are behind in real time. When one of them starts a flow in the model's past,
the single-group model rolls back **every** flow to that time and re-simulates them all.

On a Llama-3-405B-shape model with 16 layers (Megatron, tensor parallel 8 x pipeline 16,
128 simulated H100s, filled `h100_v2` database), with one group:

- rollbacks and re-simulation took 78-83 s of the network model's 103-106 s;
- 86% of flow arrivals rolled back, each reviving about 186 flows;
- only 0.24% of those revived flows shared a link with the late flow, directly or through
  other flows.

## Why the results do not change

Max-min fairness (progressive filling) allocates each connected component of the
flow-link graph independently. A flow's rate depends only on flows that share a link with
it, directly or through a chain of other flows. Flows in another group keep the same rate
history whether or not the late flow exists, so redoing them reproduces what we already
had.

## How it works

- **Groups.** A group owns a set of links, every flow whose route uses them, and a clock.
  Its state has the same form as the single-group model's: running flows, pending flows,
  flows per link, completed flows and their speed histories. Progressive filling,
  completion, emission and rollback run per group with unchanged code. Loopback flows
  (inside a host) use no links, so each is its own group.
- **Scheduler.** `run_one_step` steps the group with the earliest next event, taken from a
  heap with stale entries skipped. Completions at the same nanosecond are batched across
  groups, so the server sees completions in the same global order as before.
- **Arrival.** A new flow's route is resolved as before, including the global ECMP
  counters. Then:
  - if it uses no group's links, a new group starts at the current time;
  - if it uses one group's links, that group alone rolls back when the flow starts more
    than a microsecond in its past (the single-group model's rule);
  - if it uses several groups' links, they are rolled back to a common time and merged.
  
  The rollback result lists only the revived flows of the rolled-back groups. The server's
  re-simulation loop is unchanged.
- **Horizon.** The server passes the earliest of:
  - any rank's current time;
  - the next queued event;
  - the event being handled.
  
  No flow starts before it: 0 of 403,968 arrivals on `405b-l16`, and 0 of 28,032 on W1
  (16x8). Completed flows that ended before the horizon can never be revived, so they are
  dropped, and a group left with nothing is freed. Its links go back to no group.
- **Start-time changes.** The server can delay a pending flow's start
  (`update_flow_start_ts`). With groups, a flow that has already started in its group is
  not moved, and the call is counted. No such call reached the network model on
  `405b-l16` or W1: the server shifts the dependent events itself.

## How to check it

- **Recorded replay.** Build the server with `PHANTORA_NETSIM_RECORD=<path in the
  container>` and every call into the network model is appended to that file with its
  result: arrivals, steps, start-time changes, horizons. `netsim_replay <netconfig.toml>
  <file>` feeds the calls to a fresh model built from the same netconfig. It reports results
  that differ and each flow's final completion time (its last reported completion, after
  rollbacks).
  - A model replaying its own recording must match exactly. The single-group model on W1
    and `405b-l16`, and the grouped model on `405b-l16`, do.
- **End to end.** Compare step times and collectives with the single-group build:
  `cluster-sim/perf/run.sh` benchmarks plus the built-in workloads.

## Acceptance

In floating point the results can differ in the last bits (see Results), so the bar was:
- runs without rollbacks (`tt8b`, `w4-128`): step times and collectives identical;
- rollback-heavy runs (`405b-l16`, W1): step times identical or within the single-group
  build's run-to-run spread, collectives identical;
- recorded replay: no final completion time in another microsecond (the server's resolution).

All three hold (Results below). `405b-l16` and the full 405B give identical step times too.

## Results

`405b-l16` single-group recording (403,968 flows, 19.5 M steps) replayed through both models:

| | single group | groups |
|---|---|---|
| replay time | 49.5 s | **8.0 s** |
| rollbacks, flows revived | about 348 k, about 64 M | 40 k, 0.9 M |
| final completion times that differ | (reference) | 4,031, at most 735 ns |
| ... in another microsecond (what the server sees) | | **0** |

The differences are floating-point. Per group, a flow's rate is a sum of fewer, larger
progressive-filling increments, and its bytes are summed over fewer, longer intervals.

End to end, server built from this branch against the single-group build (same image, one
run at a time on the same cores):

| run | single group | groups | step times, collectives |
|---|---|---|---|
| `405b-l16` simulation | 255-260 s | **177 s (-31%)** | identical |
| `405b-l16` real time per training step | 66-74 s | 42-46 s | |
| W1, 16x8 | 78.2 s | 76.6 s | collectives identical; steps within W1's run-to-run spread |
| `tt8b`, `w4-128` | 29.1 s, 69.7 s | 29.1 s, 69.5 s | identical |
| W3, W5, W6, W7 (8 GPUs) | 26 / 34 / 20 / 27 s | same | collectives identical; steps within stock's run-to-run spread |

**Scaling.** The full model (128 layers), same machine, one run at a time:

| | stock server (image `e6013690bf33`) | single group (current server) | groups |
|---|---|---|---|
| simulation (3 iterations) | 5,241 s | 3,382 s | **999 s** |
| real time per training step | 1,613-1,791 s | 1,037-1,162 s | **314-319 s** |
| simulated step | 26.28 s | 26.28 s | 26.28 s (same microseconds) |
| collectives, checks | 764, `ok: true` | same | same |

With groups, real time per step grows 7x for 8x the layers (42-46 s at 16 layers); with one
group it grows 16x, because each rollback revives more flows (128 us per rollback at 16
layers, 667 us at 128).

Grouped `405b-l16` with the horizon:
- at most 7,561 groups alive at once, and the largest held 1,024 flows;
- 9 merges in the run;
- 397,624 of 403,968 completed flows dropped;
- 11.1 M steps instead of 19.5 M.

The network model's work fell from about 106 s to about 4 s. The server now waits on the
ranks for 114 of 186 s. What is left on its side is message handling: CUDA calls 28 s,
parsing 14 s, replies 13 s, timeline 6 s.

## Not done

- **Splitting live groups** (when flows that kept a group together complete): not needed.
  Groups stay small and are freed when they empty.
- **Groups in parallel:** the server takes completions one at a time; the network model is
  no longer where the time goes.
