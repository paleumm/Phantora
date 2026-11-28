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
