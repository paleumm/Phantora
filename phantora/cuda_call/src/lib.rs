// use capi::Dim3;
use serde::{Deserialize, Serialize};
use serde_big_array::BigArray;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CudaStream {
    pub device: i32,
    pub id: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CudaEvent {
    pub device: i32,
    pub stream: i32,
    pub id: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CudaMemcpyKind {
    HostToHost,
    HostToDevice,
    PinnedHostToDevice,
    DeviceToHost,
    DeviceToPinnedHost,
    DeviceToDevice,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NcclDatatype {
    I8,
    U8,
    I32,
    U32,
    I64,
    U64,
    F16,
    F32,
    F64,
    Bf16,
}

impl NcclDatatype {
    pub fn size(&self) -> usize {
        match self {
            NcclDatatype::I8 => 1,
            NcclDatatype::U8 => 1,
            NcclDatatype::I32 => 4,
            NcclDatatype::U32 => 4,
            NcclDatatype::I64 => 8,
            NcclDatatype::U64 => 8,
            NcclDatatype::F16 => 2,
            NcclDatatype::F32 => 4,
            NcclDatatype::F64 => 8,
            NcclDatatype::Bf16 => 2,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NcclReduceOp {
    Sum,
    Prod,
    Max,
    Min,
    Avg,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct NcclComm {
    pub rank: i32,
    #[serde(with = "BigArray")]
    pub id: [u8; 128],
}

// Host use only, will be ignored in (de)serialization
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct LocalPtr<T> {
    pub inner: *mut T,
}

impl<T> Serialize for LocalPtr<T> {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serializer.serialize_u64(0)
    }
}

impl<'de, T> Deserialize<'de> for LocalPtr<T> {
    fn deserialize<D>(_: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        Ok(LocalPtr {
            inner: std::ptr::null_mut(),
        })
    }
}

#[derive(strum::Display, Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CudaCall {
    // CUDA runtime calls
    CudaMemcpyAsync {
        size: usize,
        kind: CudaMemcpyKind,
        stream: CudaStream,
    },
    CudaDeviceSynchronize(i32),
    CudaStreamSynchronize(CudaStream),
    CudaStreamWaitEvent {
        stream: CudaStream,
        event: CudaEvent,
    },
    CudaStreamQuery(CudaStream),
    CudaEventRecord(CudaEvent),
    CudaEventSynchronize(CudaEvent),
    CudaEventQuery(CudaEvent),
    CudaAddLatency(CudaStream, i64),

    // we just add flash attention calls in an ad-hoc way
    FlashAttnCall {
        // cudaLaunchKernel params
        stream: CudaStream,
        // kernel_name: String,
        // grid_dim: Dim3,
        // block_dim: Dim3,
        // shared_mem: usize,
        // flash attention params
        is_fwd: bool,
        is_bf16: bool,
        batch_size: i32,
        seqlen_q: i32,
        seqlen_k: i32,
        num_heads: i32,
        num_heads_k: i32,
        head_size: i32,
        window_size_left: i32,
        window_size_right: i32,
        is_causal: bool,
    },

    // NCCL calls
    NcclGetUniqueId,
    NcclCommInitRank {
        device: i32,
        rank: i32,
        nranks: i32,
        #[serde(with = "BigArray")]
        id: [u8; 128],
    },
    NcclCommSplit {
        comm: NcclComm,
        color: i32,
        key: i32,
        // FOLLOWING FIELDS ARE HOST USE ONLY
        // IGNORE IN SIMULATOR
        rank_out: LocalPtr<i32>,
        nrank_out: LocalPtr<i32>,
        id_out: LocalPtr<u8>,
    },
    NcclBcast {
        count: usize,
        dtype: NcclDatatype,
        root: i32,
        comm: NcclComm,
        stream: CudaStream,
    },
    NcclAllReduce {
        count: usize,
        dtype: NcclDatatype,
        op: NcclReduceOp,
        comm: NcclComm,
        stream: CudaStream,
    },
    NcclAllGather {
        count: usize,
        dtype: NcclDatatype,
        comm: NcclComm,
        stream: CudaStream,
    },
    NcclReduceScatter {
        count: usize,
        dtype: NcclDatatype,
        op: NcclReduceOp,
        comm: NcclComm,
        stream: CudaStream,
    },
    NcclSend {
        count: usize,
        dtype: NcclDatatype,
        peer: i32,
        comm: NcclComm,
        stream: CudaStream,
    },
    NcclRecv {
        count: usize,
        dtype: NcclDatatype,
        peer: i32,
        comm: NcclComm,
        stream: CudaStream,
    },
    NcclP2pGroup {
        calls: Vec<CudaCall>,
    },

    ReadTimer(CudaStream),

    /// A zero-duration marker on a stream (e.g. a training-step boundary, tag = step
    /// index), recorded in the timeline when the stream reaches it. Sent by
    /// `phantora_mark` (Python: tests/phantora_utils.py `mark_step`).
    PhantoraMarker(CudaStream, i64),

    /// A kernel launched from outside PyTorch's own libraries (a custom CUDA extension,
    /// Triton, ...). The simulator cannot time it: it is charged zero time and listed in
    /// <db>.dropped_ops.csv as kernel:<lib>:<name>. `lib_path` is the launching library.
    /// Keep new variants last: bincode encodes the variant index, and timelines written
    /// before must still decode.
    UntimedKernel {
        lib_path: String,
        name: String,
    },

    /// Virtual data parallel (tests/phantora_vtp.py): a ring collective of `n` members over the
    /// hosts host-(j + k * stride), k = 0 .. n-1, where host-j sends this call. Only host-j runs a
    /// process: the others are copies of it, so the whole ring starts when this stream reaches it.
    /// `kind`: 0 all-reduce, 1 all-gather, 2 reduce-scatter, 3 broadcast (root = host-j); `bytes`
    /// as an NCCL call's count x dtype size. The ring is issued `mult` times side by side (the
    /// TP indices of a virtual TP group). Sent by `phantora_virtual_ring`.
    VirtualRing {
        stream: CudaStream,
        kind: u8,
        bytes: usize,
        n: u32,
        stride: i32,
        mult: u32,
    },
}

impl CudaCall {
    pub fn get_nccl_comm(&self) -> Option<NcclComm> {
        use CudaCall::*;
        match self {
            NcclBcast { comm, .. }
            | NcclAllReduce { comm, .. }
            | NcclAllGather { comm, .. }
            | NcclReduceScatter { comm, .. } => Some(comm.clone()),
            _ => None,
        }
    }

    pub fn get_cuda_stream(&self) -> Option<CudaStream> {
        use CudaCall::*;
        match self {
            CudaMemcpyAsync { stream, .. } => Some(*stream),
            CudaStreamSynchronize(stream) => Some(*stream),
            CudaStreamWaitEvent { stream, .. } => Some(*stream),
            CudaEventRecord(event) | CudaEventSynchronize(event) | CudaEventQuery(event) => {
                Some(CudaStream {
                    device: event.device,
                    id: event.stream,
                })
            }
            NcclBcast { stream, .. }
            | NcclAllReduce { stream, .. }
            | NcclAllGather { stream, .. }
            | NcclReduceScatter { stream, .. } => Some(*stream),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct HostId {
    pub hostname: String,
    pub pid: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ResponseId {
    pub host: HostId,
    pub tid: i32,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct CudaCallMsg {
    pub id: ResponseId,
    pub curr_time: i64,
    pub call: CudaCall,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct SyncResponse {
    pub end_time: i64,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct SplitResponse {
    pub rank: i32,
    pub nranks: i32,
    #[serde(with = "BigArray")]
    pub id: [u8; 128],
    pub sync: SyncResponse,
}

pub mod capi;
