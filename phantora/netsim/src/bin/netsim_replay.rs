//! Replay a recorded run of the network model (see `netsim::record`) and compare.
//!
//!   netsim_replay <netconfig.toml> <record file>
//!
//! Feeds every recorded call (flow arrivals, steps, start-time changes) to a fresh network
//! model built from the run's netconfig, in order, and reports:
//! - calls whose result differs from the recording (the first few in detail);
//! - each flow's final completion time (its last reported completion, after any rollbacks):
//!   how many differ from the recording, by how much, and how many land in another
//!   microsecond (the server works in microseconds).
//! After the recording ends, the model is stepped until no flow is left, so flows the
//! recording completed only later are compared too.
//!
//! With PHANTORA_NETSIM_GROUPS=0 (the single-group model that recorded the run) every result
//! must match exactly: that checks the harness. With groups (default), rollbacks and steps
//! differ by design; the final completion times are what must agree.
use std::collections::HashMap;
use std::fs::File;
use std::io::BufReader;

use netsim::record::{ArriveResult, Call, Done};
use netsim::simulator::{Executor, OnEventResult, SimulatorBuilder};
use netsim::{app::AppEventKind, Event, Token, TraceRecord};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: netsim_replay <netconfig.toml> <record file>");
        std::process::exit(2);
    }
    let netconfig: netsim::config::Config = netsim::config::read_config(&args[1]);
    let cluster = netsim::config::build_cloud(&netconfig);
    let mut sim = SimulatorBuilder::new()
        .with_setting(netconfig.simulator)
        .cluster(cluster)
        .host_mapping(netconfig.host_mapping)
        .build()
        .expect("network model");

    let mut input = BufReader::with_capacity(1 << 22, File::open(&args[2]).expect("record file"));
    let started = std::time::Instant::now();
    let (mut n_arrive, mut n_step, mut n_update, mut n_horizon) = (0u64, 0u64, 0u64, 0u64);
    let (mut bad_arrive, mut bad_step) = (0u64, 0u64);
    let mut shown = 0;
    // token -> end time (start + duration) of its last reported completion
    let mut rec_end: HashMap<Token, u64> = HashMap::new();
    let mut new_end: HashMap<Token, u64> = HashMap::new();
    let note = |m: &mut HashMap<Token, u64>, d: &[Done]| {
        for x in d {
            if let Some(t) = x.token {
                m.insert(t, x.start + x.dura);
            }
        }
    };
    let done_of = |k: &AppEventKind| -> (u8, Vec<Done>) {
        match k {
            AppEventKind::FlowComplete(v) => (
                0,
                v.iter()
                    .map(|r: &TraceRecord| Done { token: r.flow.token, start: r.ts, dura: r.dura.unwrap_or(0) })
                    .collect(),
            ),
            _ => (1, vec![]),
        }
    };

    loop {
        let call: Call = match bincode::deserialize_from(&mut input) {
            Ok(c) => c,
            Err(e) => match *e {
                bincode::ErrorKind::Io(ref io) if io.kind() == std::io::ErrorKind::UnexpectedEof => break,
                _ => panic!("record file: {e}"),
            },
        };
        match call {
            Call::Arrive { recs, result } => {
                n_arrive += 1;
                let recs = recs.into_iter().map(|(ts, f)| TraceRecord::new(ts, f, None)).collect();
                let got = match sim.on_event(Event::FlowArrive(recs)) {
                    OnEventResult::Ok => ArriveResult::Ok,
                    OnEventResult::SimulationFinished => ArriveResult::Finished,
                    OnEventResult::Rollback(t) => ArriveResult::Rollback(t),
                };
                if got != result {
                    bad_arrive += 1;
                    if shown < 5 && !sim.grouped() {
                        shown += 1;
                        eprintln!("arrival #{n_arrive}: recorded {:?}, got {:?}", short(&result), short(&got));
                    }
                }
            }
            Call::Step { until, ts, kind, done } => {
                n_step += 1;
                note(&mut rec_end, &done);
                let ev = sim.run_one_step(until);
                let (gk, gd) = done_of(&ev.event);
                note(&mut new_end, &gd);
                if ev.ts != ts || gk != kind || gd != done {
                    bad_step += 1;
                    if shown < 5 && !sim.grouped() {
                        shown += 1;
                        eprintln!(
                            "step #{n_step}: recorded ts {ts} {} done, got ts {} {} done",
                            done.len(),
                            ev.ts,
                            gd.len()
                        );
                    }
                }
            }
            Call::UpdateStart { flow, new_ts } => {
                n_update += 1;
                sim.update_flow_start_ts(&flow, new_ts);
            }
            Call::Horizon { ts } => {
                n_horizon += 1;
                sim.set_horizon(ts);
            }
        }
    }
    // Finish whatever is left in the replayed model.
    let mut tail_steps = 0u64;
    loop {
        let ev = sim.run_one_step(None);
        let (_, gd) = done_of(&ev.event);
        if gd.is_empty() {
            break;
        }
        tail_steps += 1;
        note(&mut new_end, &gd);
    }

    let mut differ = 0u64;
    let mut differ_us = 0u64;
    let mut max_abs = 0u64;
    let mut missing = 0u64;
    for (t, &e) in &rec_end {
        match new_end.get(t) {
            None => missing += 1,
            Some(&g) => {
                if g != e {
                    differ += 1;
                    max_abs = max_abs.max(g.abs_diff(e));
                }
                if g / 1000 != e / 1000 {
                    differ_us += 1;
                }
            }
        }
    }
    let extra = new_end.keys().filter(|t| !rec_end.contains_key(t)).count();
    println!(
        "model: {}; calls: {n_arrive} arrivals, {n_step} steps, {n_update} start-time changes, {n_horizon} horizons; replayed in {:.1} s",
        if sim.grouped() { "groups" } else { "single group" },
        started.elapsed().as_secs_f64()
    );
    if let Some(g) = sim.group_stats() {
        println!(
            "groups: {} created, {} merged, {} freed, {} max live, {} max flows in one; {} rollbacks reviving {} flows; {} completed flows dropped; {} start-time changes ignored; {} flows before the horizon",
            g.created, g.merged, g.freed, g.max_live, g.max_flows_in_group, g.rollbacks, g.revived,
            g.retired_collected, g.ignored_updates, g.horizon_violations
        );
    }
    println!("results differing from the recording: {bad_arrive} arrivals, {bad_step} steps; {tail_steps} steps after the recording");
    println!(
        "final completion times: {} flows; {differ} differ (max {max_abs} ns), {differ_us} in another microsecond; {missing} never completed; {extra} not completed in the recording",
        rec_end.len()
    );
}

fn short(r: &ArriveResult) -> String {
    match r {
        ArriveResult::Rollback(v) => format!("Rollback({} flows)", v.len()),
        x => format!("{x:?}"),
    }
}
