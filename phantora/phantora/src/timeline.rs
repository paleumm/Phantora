use crate::event_queue::{Action, EventId};
use serde::{Deserialize, Serialize};
use std::fs;
use std::io;
use std::io::Write;
use std::path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Record {
    Action { id: EventId, action: Action },
    Span { id: EventId, start: i64, end: i64 },
}

impl Record {
    #[inline]
    pub fn new_span(id: EventId, start: i64, end: i64) -> Self {
        Record::Span { id, start, end }
    }

    #[inline]
    pub fn new_action(id: EventId, action: Action) -> Self {
        Record::Action { id, action }
    }
}

pub(crate) struct Timeline {
    writer: io::BufWriter<fs::File>,
}

impl Timeline {
    pub(crate) fn new<P: AsRef<path::Path>>(path: P) -> io::Result<Self> {
        let file = fs::File::create(path)?;
        Ok(Self {
            writer: io::BufWriter::new(file),
        })
    }

    pub(crate) fn write(&mut self, rec: &Record) -> io::Result<()> {
        let _t = crate::prof::time(crate::prof::K::Timeline);
        let len = bincode::serialized_size(rec).unwrap();
        let buf = bincode::serialize(rec).unwrap();
        self.writer.write_all(&len.to_be_bytes())?;
        self.writer.write_all(&buf)?;
        Ok(())
    }

    /// Records stay in the buffer until this is called: the server calls it whenever it
    /// has no message waiting and at each rank's exit, so the file is complete whenever
    /// the server is idle (in particular when the run ends and it is stopped).
    pub(crate) fn flush(&mut self) -> io::Result<()> {
        self.writer.flush()
    }
}

/// `--lite-file`: what step times and network traffic need, as text, instead of the full timeline.
/// Lines (one event per line, in the order the server decides them):
///   M,<id>,<hostname>,<pid>,<device>,<tag>     a step marker (phantora_utils.mark_step)
///   F,<id>,<bytes>,<src host>,<dst host>[,<src>,<dst>]...   a flow between two different hosts,
///                                              then its copies (netsim::Flow::mirrors), same bytes each
///   S,<id>,<start us>,<end us>                 a span of one of those events; after a rollback the
///                                              same id is written again, and the LAST span counts
/// Flows inside a host (loopback) and compute kernels are not written.
pub(crate) struct LiteLog {
    writer: io::BufWriter<fs::File>,
    ids: std::collections::HashSet<EventId>,
}

impl LiteLog {
    pub(crate) fn new<P: AsRef<path::Path>>(path: P) -> io::Result<Self> {
        Ok(Self { writer: io::BufWriter::new(fs::File::create(path)?), ids: Default::default() })
    }

    pub(crate) fn action(&mut self, id: EventId, action: &Action) -> io::Result<()> {
        use crate::simulator::ComputeMeta;
        use cuda_call::CudaCall;
        match action {
            Action::Computation(node, _, ComputeMeta::Cuda(CudaCall::PhantoraMarker(stream, tag))) => {
                self.ids.insert(id);
                writeln!(self.writer, "M,{},{},{},{},{}", id, node.0.hostname, node.0.pid, stream.device, tag)
            }
            Action::Communication(flow, _) if flow.src != flow.dst => {
                if !self.ids.insert(id) {
                    return Ok(());
                }
                write!(self.writer, "F,{},{},{},{}", id, flow.bytes, flow.src, flow.dst)?;
                for (s, d) in &flow.mirrors {
                    write!(self.writer, ",{},{}", s, d)?; // copies of the flow (virtual data parallel)
                }
                writeln!(self.writer)
            }
            _ => Ok(()),
        }
    }

    pub(crate) fn span(&mut self, id: EventId, start: i64, end: i64) -> io::Result<()> {
        if self.ids.contains(&id) {
            writeln!(self.writer, "S,{},{},{}", id, start, end)?;
        }
        Ok(())
    }

    pub(crate) fn flush(&mut self) -> io::Result<()> {
        self.writer.flush()
    }
}
