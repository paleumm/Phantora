//! Wall-time counters for phantora_server's main loop and the network model (where does a
//! run's time go). Off unless PHANTORA_PROFILE is set in the server's environment, or the
//! binary was built with PHANTORA_PROFILE_BUILD set; then a table goes to stderr (sim.log)
//! every 10 s. Each counter costs two clock reads when on and nothing measurable when off.
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

#[derive(Clone, Copy)]
#[repr(usize)]
pub enum K {
    Recv,
    Parse,
    Cuda,
    Torch,
    Exit,
    Pump,
    Timeline,
    Send,
    NetsimArrive,
    NetsimStep,
    TorchEstimate,
    NsConverge,
    NsCompleteFlows,
    NsEmitReady,
    NsNextTime,
    NsAddFlow,
    NsRollback,
    NsLoopIter,
    NsResim,
    NsRollbackFlows,
}
const NAMES: [&str; NK] = [
    "recv (waiting for ranks)",
    "parse message",
    "handle cuda call",
    "handle torch call",
    "handle exit",
    "pump parked syncs",
    "  timeline write",
    "  send response",
    "  netsim flow arrive",
    "  netsim run_one_step",
    "  torch estimate",
    "    ns: max-min converge",
    "    ns: complete_flows",
    "    ns: emit_ready_flows",
    "    ns: next event time",
    "    ns: add_flow",
    "    ns: rollback_to",
    "    ns: loop iterations",
    "  re-simulation after rollback",
    "  flows revived per rollback (count)",
];
const NK: usize = 20;
static NS: [AtomicU64; NK] = [const { AtomicU64::new(0) }; NK];
static N: [AtomicU64; NK] = [const { AtomicU64::new(0) }; NK];

pub fn enabled() -> bool {
    static E: OnceLock<bool> = OnceLock::new();
    *E.get_or_init(|| {
        std::env::var_os("PHANTORA_PROFILE").is_some() || option_env!("PHANTORA_PROFILE_BUILD").is_some()
    })
}

pub struct Guard(K, Instant);
impl Drop for Guard {
    fn drop(&mut self) {
        let ns = self.1.elapsed().as_nanos() as u64;
        NS[self.0 as usize].fetch_add(ns, Ordering::Relaxed);
        N[self.0 as usize].fetch_add(1, Ordering::Relaxed);
    }
}
/// Add `n` to a counter's call count without timing anything.
pub fn count(k: K, n: u64) {
    if enabled() {
        N[k as usize].fetch_add(n, Ordering::Relaxed);
    }
}

#[inline]
pub fn time(k: K) -> Option<Guard> {
    if enabled() {
        Some(Guard(k, Instant::now()))
    } else {
        None
    }
}

pub fn maybe_report() {
    if !enabled() {
        return;
    }
    static START: OnceLock<Instant> = OnceLock::new();
    static LAST: AtomicU64 = AtomicU64::new(0);
    let start = *START.get_or_init(Instant::now);
    let now = start.elapsed().as_secs();
    if now < LAST.load(Ordering::Relaxed) + 10 {
        return;
    }
    LAST.store(now, Ordering::Relaxed);
    let mut s = format!("PHANTORA_PROFILE t={}s\n", now);
    for (i, name) in NAMES.iter().enumerate() {
        let ns = NS[i].load(Ordering::Relaxed);
        let n = N[i].load(Ordering::Relaxed);
        if n > 0 {
            s += &format!(
                "  {:<28} {:>10.3} s {:>12} calls {:>9.2} us/call\n",
                name,
                ns as f64 / 1e9,
                n,
                ns as f64 / 1e3 / n as f64
            );
        }
    }
    eprint!("{}", s);
}
