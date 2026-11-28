//! Recording of the network model's inputs and outputs, for offline replay
//! (`netsim_replay`). Off unless the binary is built with `PHANTORA_NETSIM_RECORD=<path>`:
//! the path is inside the simulator container (e.g. `/phantora/tests/traces/netsim.rec`).
//! Every call from the server -- a flow arrival, a step, a start-time change -- is appended
//! with its result, so a replay can feed the same calls to another implementation and
//! compare what it returns.
use std::fs::File;
use std::io::{BufWriter, Write};

use serde::{Deserialize, Serialize};

use crate::{Flow, Timestamp, Token};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum ArriveResult {
    Ok,
    Finished,
    Rollback(Vec<Option<Token>>),
}

/// A completed flow as `run_one_step` reports it.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct Done {
    pub token: Option<Token>,
    pub start: Timestamp,
    pub dura: Timestamp,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Call {
    Arrive {
        recs: Vec<(Timestamp, Flow)>,
        result: ArriveResult,
    },
    Step {
        until: Option<Timestamp>,
        ts: Timestamp,
        /// 0: flows completed (possibly none), 1: another kind of event (timers).
        kind: u8,
        done: Vec<Done>,
    },
    UpdateStart {
        flow: Flow,
        new_ts: Timestamp,
    },
    /// The earliest time any future flow can start, from the server.
    Horizon {
        ts: Timestamp,
    },
}

pub struct Recorder {
    out: BufWriter<File>,
}

impl Recorder {
    /// A recorder when the binary was built with `PHANTORA_NETSIM_RECORD`, else `None`.
    pub fn from_build() -> Option<Recorder> {
        let path = option_env!("PHANTORA_NETSIM_RECORD")?;
        let file = File::create(path).unwrap_or_else(|e| panic!("netsim record {path}: {e}"));
        eprintln!("netsim: recording every call to {path}");
        Some(Recorder {
            out: BufWriter::with_capacity(1 << 22, file),
        })
    }

    pub fn write(&mut self, call: &Call) {
        bincode::serialize_into(&mut self.out, call).expect("netsim record write");
    }

    pub fn flush(&mut self) {
        let _ = self.out.flush();
    }
}
