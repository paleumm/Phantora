"""Virtual tensor parallelism for Phantora (experimental): run ONE process per TP group.

With PHANTORA_VIRTUAL_TP=V, each pipeline stage runs one process (TP rank 0) instead of V. That process
builds the TP rank 0 shard as usual, but its TP group is a stand-in of size V:

- TP collectives move no data. Each one is charged on a side stream, the way NCCL runs it, for the
  time Phantora would give a ring of V GPUs inside one host: its latency (base + steps x hop,
  `--nccl-*-latency-us`) plus the bytes of one ring flow at the within-server speed (`loopback_speed`).
  Phantora runs flows inside a host at that fixed speed without sharing, so this is the same time.
- Point-to-point sends and receives (pipeline parallel) are issued V times: the V TP ranks of a stage
  each send their own shard to the next stage at the same time, so the network sees V flows.

- Collectives of groups that exist once per TP index (data parallel, tied embedding) are issued V times,
  on V groups with the same members (each its own communicator and stream), as the V TP indices do.

Only valid where the TP ranks of a group are interchangeable and the TP group is inside one host
(checked on Megatron TP=8 x PP=16: identical step markers and flows on the 8 GPUs of every host).
Not multiplied: unbatched point-to-point, groups combining TP with others (TP x DP when DP > 1).

Environment: PHANTORA_VIRTUAL_TP (V), PHANTORA_VTP_LOOPBACK_GBPS (within-server speed, Gbit/s),
PHANTORA_VTP_LATENCY ("base,hop" in us, or "off").
"""
import ctypes
import math
import os

import torch
import torch.distributed as dist

V = int(os.environ.get("PHANTORA_VIRTUAL_TP", "0") or 0)
LOOPBACK_GBPS = float(os.environ.get("PHANTORA_VTP_LOOPBACK_GBPS", "2880"))
_lat = os.environ.get("PHANTORA_VTP_LATENCY", "6.6,2.7")
BASE_US, HOP_US = (0.0, 0.0) if _lat == "off" else tuple(float(x) for x in _lat.split(","))

_lib = None
_side = {}
_DEBUG = bool(os.environ.get("PHANTORA_VTP_DEBUG"))


def enabled():
    return V > 1


def _stream_ids(stream):
    ptr = stream.cuda_stream
    if ptr:
        device, sid = ctypes.cast(ptr, ctypes.POINTER(ctypes.c_int * 2)).contents
        return device, sid
    return torch.cuda.current_device(), 0


def _latency_us(allreduce):
    steps = 2 * (V - 1) if allreduce else V - 1
    us = BASE_US + steps * HOP_US
    return 0 if us <= 0 else max(1, round(us))


def _ring_flow_bytes(kind, nbytes):
    """Bytes of one ring flow, as phantora/src/nccl_ops.rs: nbytes = the call's count x dtype size."""
    if kind == "allreduce":
        return nbytes * 2 * (V - 1) // V
    if kind == "bcast":
        return nbytes
    return nbytes * (V - 1)  # allgather (count = per-rank input), reduce_scatter (count = per-rank output)


class _Work(dist.Work):
    def __init__(self, event):
        super().__init__()
        self._ev = event

    def wait(self, timeout=None):
        torch.cuda.current_stream().wait_event(self._ev)
        return True

    def is_completed(self):
        return True


def _charge(kind, nbytes):
    global _lib
    if _lib is None:
        _lib = ctypes.CDLL("libcuda.so.1")
    us = _latency_us(kind == "allreduce")
    if nbytes and kind != "barrier":
        # the server ends a flow on a whole microsecond: round the flow time up
        us += math.ceil(_ring_flow_bytes(kind, nbytes) * 8 / (LOOPBACK_GBPS * 1e3))
    cur = torch.cuda.current_stream()
    dev = torch.cuda.current_device()
    side = _side.get(dev)
    if side is None:
        side = _side[dev] = torch.cuda.Stream(device=dev)
    start = torch.cuda.Event()
    start.record(cur)
    side.wait_event(start)
    d, s = _stream_ids(side)
    _lib.cuda_add_latency(ctypes.c_int(d), ctypes.c_int(s), ctypes.c_int64(max(int(round(us)), 0)))
    end = torch.cuda.Event()
    end.record(side)
    return _Work(end)


def _nbytes(t):
    return t.numel() * t.element_size()


class VirtualTPGroup(dist.ProcessGroup):
    """A TP group of size V in which this process is rank 0 and the other V-1 ranks are virtual."""

    def __init__(self):
        super().__init__(0, V)
        self._vtp_name = "phantora_vtp"

    @property
    def group_name(self):
        # ProcessGroup.group_name comes from a backend, and this group has none
        return self._vtp_name

    def _do(self, kind, nbytes):
        return _charge(kind, nbytes)

    def allreduce(self, tensors, opts=None):
        return self._do("allreduce", sum(_nbytes(t) for t in tensors))

    def allreduce_coalesced(self, tensors, opts=None):
        return self._do("allreduce", sum(_nbytes(t) for t in tensors))

    def _allgather_base(self, output, input, opts=None):
        return self._do("allgather", _nbytes(input))

    def allgather(self, output_lists, inputs, opts=None):
        return self._do("allgather", sum(_nbytes(t) for t in inputs))

    def allgather_into_tensor_coalesced(self, outputs, inputs, opts=None):
        return self._do("allgather", sum(_nbytes(t) for t in inputs))

    def _reduce_scatter_base(self, output, input, opts=None):
        return self._do("reduce_scatter", _nbytes(output))

    def reduce_scatter(self, outputs, input_lists, opts=None):
        return self._do("reduce_scatter", sum(_nbytes(t) for t in outputs))

    def reduce_scatter_tensor_coalesced(self, outputs, inputs, opts=None):
        return self._do("reduce_scatter", sum(_nbytes(t) for t in outputs))

    def broadcast(self, tensors, opts=None):
        return self._do("bcast", sum(_nbytes(t) for t in tensors))

    def barrier(self, opts=None):
        return _charge("barrier", 0)


# ---------------------------------------------------------------- virtual data parallel
# With PHANTORA_VIRTUAL_DP=n (on top of virtual TP, Megatron), only data-parallel copy 0 runs: one process
# per pipeline stage. Its data-parallel group is a stand-in of size n in which it is rank 0. Each collective
# on it is one call to the simulator (CudaCall::VirtualRing) that builds the whole ring over the hosts of the
# n copies, host-(j + k x stride), V rings side by side (the TP indices), so the network carries exactly the
# flows of the real run. The simulator repeats copy 0's other flows between hosts (pipeline sends, embedding
# group) for copies 1..n-1 (PHANTORA_VDP_COPIES, set by run_phantora.py), so shared links see every copy.
# Valid when the copies are interchangeable (same work, same timing): data parallel with identical shards.

VDP = int(os.environ.get("PHANTORA_VIRTUAL_DP", "0") or 0)
VDP_STRIDE = int(os.environ.get("PHANTORA_VDP_COPY_STRIDE", "1") or 1)
_RING_KIND = {"allreduce": 0, "allgather": 1, "reduce_scatter": 2, "bcast": 3}


def _ring(kind, nbytes):
    global _lib
    if _lib is None:
        _lib = ctypes.CDLL("libcuda.so.1")
    cur = torch.cuda.current_stream()
    dev = torch.cuda.current_device()
    side = _side.get(("vdp", dev))
    if side is None:
        side = _side[("vdp", dev)] = torch.cuda.Stream(device=dev)
    start = torch.cuda.Event()
    start.record(cur)
    side.wait_event(start)
    d, s = _stream_ids(side)
    _lib.phantora_virtual_ring(ctypes.c_int(d), ctypes.c_int(s), ctypes.c_int(_RING_KIND[kind]),
                               ctypes.c_uint64(nbytes), ctypes.c_int(VDP), ctypes.c_int(VDP_STRIDE),
                               ctypes.c_int(max(V, 1)))
    end = torch.cuda.Event()
    end.record(side)
    w = _Work(end)
    if _CM_STACK:  # inside Megatron's coalescing block: waited with the block
        _CM_STACK[-1].append(w)
    return w


class VirtualDPGroup(VirtualTPGroup):
    """A data-parallel group of size VDP in which this process (copy 0) is rank 0."""

    def __init__(self):
        dist.ProcessGroup.__init__(self, 0, VDP)
        self._vtp_name = "phantora_vdp"

    def _do(self, kind, nbytes):
        return _ring(kind, nbytes)


def _install_virtual_dp(ps):
    if ps.get_data_parallel_world_size() != 1 or ps.get_context_parallel_world_size() != 1:
        raise SystemExit("phantora_vtp: PHANTORA_VIRTUAL_DP needs one process per data-parallel group "
                         "(launch world = pipeline stages) and no context parallelism")
    from torch.distributed import distributed_c10d as c10d
    g = VirtualDPGroup()
    me = dist.get_rank()
    c10d._world.pg_group_ranks[g] = {me: 0, **{-(10**9 + me * VDP + i): i for i in range(1, VDP)}}
    c10d._world.pg_map[g] = ("nccl", None)
    c10d._world.pg_names[g] = g._vtp_name = f"phantora_vdp_{me}"
    ranks = [me] + [-(10**9 + me * VDP + i) for i in range(1, VDP)]
    for name in ("_DATA_PARALLEL_GROUP", "_DATA_PARALLEL_GROUP_WITH_CP", "_INTRA_PARTIAL_DATA_PARALLEL_GROUP_WITH_CP"):
        setattr(ps, name, g)
    ps._DATA_PARALLEL_GLOBAL_RANKS = ranks
    ps._DATA_PARALLEL_GLOBAL_RANKS_WITH_CP = ranks
    return g


def _register(group):
    """Make torch.distributed's bookkeeping know the virtual group (rank lookups, backend name)."""
    from torch.distributed import distributed_c10d as c10d
    me = dist.get_rank()
    ranks = {me: 0}
    for i in range(1, V):
        ranks[-(me * V + i) - 1] = i  # placeholder global ranks of the virtual members (never addressed)
    c10d._world.pg_group_ranks[group] = ranks
    c10d._world.pg_map[group] = ("nccl", None)
    c10d._world.pg_names[group] = f"phantora_vtp_{me}"
    group._vtp_name = f"phantora_vtp_{me}"


def _replicate_p2p():
    """Issue each point-to-point operation V times (the V TP ranks of a stage send at the same time)."""
    orig_batch = dist.batch_isend_irecv

    def batch_isend_irecv(p2p_op_list):
        return orig_batch([op for op in p2p_op_list for _ in range(V)])

    # Only the batched path (Megatron's default, batch_p2p_comm): P2POp insists on the original
    # dist.isend / dist.irecv, so those are left alone. Unbatched p2p is NOT multiplied.
    dist.batch_isend_irecv = batch_isend_irecv


_ORDER = "tp-cp-ep-dp-pp"  # Megatron's default rank order (initialize_model_parallel(order=...))
_CLONES = {}  # id(real group) -> [V-1 groups with the same members, each with its own communicator]
_CM_STACK = []  # works of copies issued inside an active _coalescing_manager block
_TP_INCLUSIVE = set()  # id() of real groups whose real-run counterpart holds V x as many ranks (world, MP, TP x DP)


def _extra_latency_us(fn_name, n_virtual):
    """Ring latency the server does not charge: the real group has V x n ranks, the virtual one n."""
    if HOP_US <= 0:
        return 0
    n_real = n_virtual * V
    steps = 2 * (n_real - n_virtual) if fn_name == "all_reduce" else (n_real - n_virtual)
    return max(1, round(steps * HOP_US))


def _issue_delayed(fn, args, kwargs, extra_us, sync):
    """Run collective `fn` from a side stream that first waits `extra_us`: the collective (on its NCCL
    stream, which follows the stream current at launch) starts that much later; compute does not."""
    global _lib
    if _lib is None:
        _lib = ctypes.CDLL("libcuda.so.1")
    cur = torch.cuda.current_stream()
    dev = torch.cuda.current_device()
    side = _side.get(("lat", dev))
    if side is None:
        side = _side[("lat", dev)] = torch.cuda.Stream(device=dev)
    ev = torch.cuda.Event()
    ev.record(cur)
    side.wait_event(ev)
    d, sid = _stream_ids(side)
    _lib.cuda_add_latency(ctypes.c_int(d), ctypes.c_int(sid), ctypes.c_int64(extra_us))
    with torch.cuda.stream(side):
        res = fn(*args, **kwargs)
    if sync:
        done = torch.cuda.Event()
        done.record(side)
        cur.wait_event(done)
    return res


class _Multi:
    """The original work plus its copies': waiting waits for all (the real step waits for every TP index)."""

    def __init__(self, first, rest):
        self._first, self._rest = first, rest

    def wait(self, *a, **k):
        if self._first is not None:
            self._first.wait(*a, **k)
        for w in self._rest:
            w.wait()
        return True

    def is_completed(self):
        return all(w.is_completed() for w in ([self._first] if self._first is not None else []) + self._rest)

    def __getattr__(self, name):
        return getattr(self._first, name)


def _wrap(fn):
    """A torch.distributed collective that adds the missing ring latency on TP-inclusive groups and issues
    copies on the clones of per-TP-index groups (see _CLONES / _TP_INCLUSIVE)."""
    import inspect
    sig = inspect.signature(fn)

    def f(*args, **kwargs):
        b = sig.bind(*args, **kwargs)
        group = b.arguments.get("group")
        gid = id(group if group is not None else dist.distributed_c10d._get_default_group())
        if _DEBUG:
            g = group if group is not None else dist.distributed_c10d._get_default_group()
            kind = "tp-inclusive" if gid in _TP_INCLUSIVE else ("cloned" if gid in _CLONES else "as is")
            print(f"[phantora_vtp] rank {dist.get_rank()} {fn.__name__} group {type(g).__name__} "
                  f"ranks {dist.get_process_group_ranks(g) if not isinstance(g, VirtualTPGroup) else 'virtual'}: {kind}",
                  flush=True)
        if gid in _TP_INCLUSIVE:
            n = group.size() if group is not None else dist.get_world_size()
            return _issue_delayed(fn, args, kwargs, _extra_latency_us(fn.__name__, n),
                                  sync=not b.arguments.get("async_op"))
        clones = _CLONES.get(gid)
        if not clones:
            return fn(*args, **kwargs)
        works = []
        for c in clones:
            b2 = sig.bind(*args, **kwargs)
            b2.arguments["group"] = c
            b2.arguments["async_op"] = True
            works.append(fn(*b2.args, **b2.kwargs))
        res = fn(*args, **kwargs)
        if _CM_STACK:  # inside a coalescing block: waited with the block (Megatron's coalescing_manager)
            _CM_STACK[-1].extend(works)
            return res
        if b.arguments.get("async_op"):
            return _Multi(res, works)
        for w in works:
            w.wait()
        return res
    f.__wrapped__ = fn
    f._phantora_vtp = True  # (torch's own collectives carry __wrapped__ too: functools.wraps)
    return f


_WRAPPED = False


def _install_wrappers():
    global _WRAPPED
    if _WRAPPED:
        return
    _WRAPPED = True
    for name in ("all_reduce", "all_gather_into_tensor", "reduce_scatter_tensor", "_all_gather_base",
                 "_reduce_scatter_base"):
        setattr(dist, name, _wrap(getattr(dist, name)))


def _replicate_per_tp_index_collectives(ps):
    """Collectives of groups that exist once per TP index (data parallel, embedding) are issued V times:
    the original call, plus one async copy on each clone group. Waiting for the original also waits for the
    copies (they share links and may take other paths, so they can end later)."""
    import inspect
    # Classify Megatron's groups by name (parallel_state globals; gloo groups carry no NCCL traffic).
    #  - once per TP index in the real run (copies over the same hosts): data parallel, embedding, context parallel
    #  - containing whole TP groups in the real run (V x as many ranks): any *TENSOR* group, model parallel,
    #    the distributed optimizer instance, the world
    per_index = ("_DATA_PARALLEL_GROUP", "_DATA_PARALLEL_GROUP_WITH_CP", "_INTRA_PARTIAL_DATA_PARALLEL_GROUP_WITH_CP",
                 "_EMBEDDING_GROUP", "_POSITION_EMBEDDING_GROUP", "_CONTEXT_PARALLEL_GROUP")
    groups, seen = [], set()
    for name in per_index:
        g = getattr(ps, name, None)
        if isinstance(g, dist.ProcessGroup) and not isinstance(g, VirtualTPGroup) and g.size() > 1 and id(g) not in seen:
            seen.add(id(g))
            groups.append(g)
    incl = [dist.distributed_c10d._get_default_group()]
    for name, g in vars(ps).items():
        if not (name.startswith("_") and name.endswith(("GROUP", "GROUP_WITH_CP")) and "GLOO" not in name):
            continue
        if ("TENSOR" in name or name in ("_MODEL_PARALLEL_GROUP", "_INTRA_DISTRIBUTED_OPTIMIZER_INSTANCE_GROUP")) \
                and isinstance(g, dist.ProcessGroup) and not isinstance(g, VirtualTPGroup):
            incl.append(g)
    for g in incl:
        if id(g) in seen:
            print(f"[phantora_vtp] warning: a group is both per-TP-index and TP-inclusive; treated as per-TP-index", flush=True)
            continue
        _TP_INCLUSIVE.add(id(g))
    # Creating a group is collective over the WHOLE world (communicators are split eagerly from the default
    # group): every rank must create every clone, in the same order, member or not.
    # Ranks cannot exchange data (the simulator never sees tensor values), so every rank lists every such
    # group itself, with Megatron's rank generator for the layout actually initialised (TP = 1).
    dp = ps.get_data_parallel_world_size()
    pp = ps.get_pipeline_model_parallel_world_size()
    cp = ps.get_context_parallel_world_size()
    gen = ps.RankGenerator(tp=1, ep=1, dp=dp, pp=pp, cp=cp, order=_ORDER)
    sets = set()
    for kind in ("dp", "dp-cp", "cp"):
        for r in gen.get_ranks(kind):
            if len(r) > 1:
                sets.add(tuple(sorted(r)))
    for r in gen.get_ranks("pp"):
        if len(r) > 1:
            sets.add(tuple(sorted({r[0], r[-1]})))  # embedding group: first and last stage
    created = {t: [dist.new_group(ranks=list(t)) for _ in range(V - 1)] for t in sorted(sets)}
    by_ranks = {}
    for g in groups:
        key = tuple(sorted(dist.get_process_group_ranks(g)))
        if key not in created:
            raise RuntimeError(f"phantora_vtp: no clones for group {key}")
        by_ranks[key] = created[key]
        _CLONES[id(g)] = created[key]

    _install_wrappers()
    wrap = _wrap
    # Megatron binds its bucket collectives at import time
    from megatron.core.distributed import param_and_grad_buffer as pgb
    pgb.dist_all_gather_func = wrap(pgb.dist_all_gather_func)
    pgb.dist_reduce_scatter_func = wrap(pgb.dist_reduce_scatter_func)
    import contextlib
    orig_cm = pgb._coalescing_manager

    @contextlib.contextmanager
    def coalescing_manager(group=None, device=None, async_ops=False):
        copies = []
        _CM_STACK.append(copies)
        try:
            if isinstance(group, VirtualTPGroup):  # no communicator: the works are collected in `copies`
                yield _Multi(None, copies)
            else:
                with orig_cm(group, device, async_ops) as cm:
                    holder = _Multi(cm, copies)
                    yield holder
        finally:
            _CM_STACK.pop()
        if not async_ops:
            for w in copies:
                w.wait()

    pgb._coalescing_manager = coalescing_manager
    return sum(1 for _ in by_ranks)


def initialize_model_parallel(parallel_state, tensor_model_parallel_size, **kw):
    """In place of parallel_state.initialize_model_parallel(tensor_model_parallel_size=V, ...)."""
    assert tensor_model_parallel_size == V, f"--tensor_parallel_size {tensor_model_parallel_size} != PHANTORA_VIRTUAL_TP {V}"
    if kw.get("expert_model_parallel_size", 1) > 1:
        raise SystemExit("phantora_vtp: expert parallelism is not supported with virtual TP")
    parallel_state.initialize_model_parallel(tensor_model_parallel_size=1, **kw)
    g = VirtualTPGroup()
    _register(g)
    me = dist.get_rank()
    ps = parallel_state
    ps._TENSOR_MODEL_PARALLEL_GROUP = g
    ps._TENSOR_MODEL_PARALLEL_GLOBAL_RANKS = [me] + [-(me * V + i) - 1 for i in range(1, V)]
    ps._MPU_TENSOR_MODEL_PARALLEL_WORLD_SIZE = V
    ps._MPU_TENSOR_MODEL_PARALLEL_RANK = 0
    if ps.get_data_parallel_world_size() == 1 and ps.get_context_parallel_world_size() == 1:
        ps._TENSOR_AND_DATA_PARALLEL_GROUP = g
        ps._TENSOR_AND_DATA_PARALLEL_GROUP_WITH_CP = g
        ps._TENSOR_AND_CONTEXT_PARALLEL_GROUP = g
    _replicate_p2p()
    n_cloned = _replicate_per_tp_index_collectives(ps)
    if VDP > 1:
        _install_virtual_dp(ps)
        print(f"[phantora_vtp] rank {me}: virtual DP={VDP} (data-parallel copy 0 only, copy stride {VDP_STRIDE})",
              flush=True)
    print(f"[phantora_vtp] rank {me}: virtual TP={V} (1 process per TP group), {n_cloned} group(s) cloned x{V}, "
          f"loopback {LOOPBACK_GBPS} Gbit/s, latency {BASE_US}+{HOP_US}/hop us", flush=True)


# ---------------------------------------------------------------- TorchTitan
# TorchTitan builds one DeviceMesh ("pp", "dp_replicate", "dp_shard", "cp", "tp"; tp innermost) and
# slices it. With virtual TP the mesh keeps its full shape: this process sits at tp = 0 and the other
# V-1 tp positions hold placeholder ranks (>= the real world size). Groups of all-real slices are created
# as usual, plus V-1 clones each (they exist once per TP index in the real run); this process's tp slice
# is the VirtualTPGroup, registered by name so DTensor's functional collectives resolve it; slices of
# placeholders only are skipped. FSDP2 then shards over the real data-parallel groups, and DTensor's TP
# collectives are charged by VirtualTPGroup.

_VTP_GROUP = None


def _virtual_group():
    global _VTP_GROUP
    if _VTP_GROUP is None:
        _VTP_GROUP = VirtualTPGroup()
        _register(_VTP_GROUP)
        torch._C._distributed_c10d._register_process_group(_VTP_GROUP.group_name, _VTP_GROUP)
    return _VTP_GROUP


def install_torchtitan():
    """Call before TorchTitan's Trainer is built; needs --parallelism.tensor_parallel_degree = V."""
    import torch.distributed.device_mesh as dm
    import torchtitan.distributed.parallel_dims as pdm

    DM = dm.DeviceMesh
    real_world = lambda: dist.get_world_size()  # noqa: E731 (the real processes)

    def has_placeholders(mesh):
        return bool((mesh.mesh >= real_world()).any())

    orig_setup = DM._setup_world_group_and_device

    def setup(self):
        if has_placeholders(self):
            return  # the default group and the device are set up already; the mesh is larger on purpose
        return orig_setup(self)

    orig_init = DM._init_process_groups

    def init_process_groups(self, backend_override):
        if not has_placeholders(self):
            return orig_init(self, backend_override)
        me, n = dist.get_rank(), real_world()
        names = []
        for d in range(self.mesh.ndim):
            for dim_mesh in self.mesh.swapdims(-1, d).reshape(-1, self.mesh.size(d)):
                ranks = dim_mesh.tolist()
                real = [r for r in ranks if r < n]
                if len(real) == len(ranks):  # all real: every process creates it, and its clones, in order
                    g = dist.new_group(ranks=ranks)
                    clones = [dist.new_group(ranks=ranks) for _ in range(V - 1)] if len(ranks) > 1 else []
                    if me in ranks:
                        names.append(g.group_name)
                        if clones:
                            _CLONES[id(g)] = clones
                elif me in ranks:
                    if len(real) != 1 or len(ranks) != V:
                        raise RuntimeError(f"phantora_vtp: mesh dim {d} mixes real and placeholder ranks: {ranks}")
                    names.append(_virtual_group().group_name)
        self._dim_group_names = names

    DM._setup_world_group_and_device = setup
    DM._init_process_groups = init_process_groups

    orig_idm = pdm.init_device_mesh

    def init_device_mesh(device_type, mesh_shape, *, mesh_dim_names=None, **kw):
        names, dims = list(mesh_dim_names or []), list(mesh_shape)
        if not names or names[-1] != "tp" or dims[-1] != V:
            return orig_idm(device_type, mesh_shape, mesh_dim_names=mesh_dim_names, **kw)
        n = real_world()
        _TP_INCLUSIVE.add(id(dist.distributed_c10d._get_default_group()))  # the world holds every TP rank
        outer = dims[:-1]
        mesh = torch.empty(dims, dtype=torch.int)
        mesh[..., 0] = torch.arange(n, dtype=torch.int).view(outer) if outer else 0  # pure TP: one process
        mesh[..., 1:] = (n + torch.arange(n * (V - 1), dtype=torch.int)).view(outer + [V - 1])
        print(f"[phantora_vtp] rank {dist.get_rank()}: TorchTitan mesh {dict(zip(names, dims))}, tp virtual "
              f"(1 process per TP group), loopback {LOOPBACK_GBPS} Gbit/s, latency {BASE_US}+{HOP_US}/hop us",
              flush=True)
        return DM(device_type, mesh, mesh_dim_names=tuple(names))

    pdm.init_device_mesh = init_device_mesh

    orig_post = pdm.ParallelDims.__post_init__

    def post_init(self):
        if self.tp != V:
            raise SystemExit(f"PHANTORA_VIRTUAL_TP={V} needs --parallelism.tensor_parallel_degree={V} (got {self.tp})")
        if self.ep > 1:
            raise SystemExit("phantora_vtp: expert parallelism is not supported with virtual TP")
        self.world_size *= V  # the simulated world: V GPUs per process
        orig_post(self)

    pdm.ParallelDims.__post_init__ = post_init
    _install_wrappers()


# ---------------------------------------------------------------- DeepSpeed (AutoTP + pipeline engine)
# The pipeline topology is built without the TP axis (the real processes are pipe x data); AutoTP gets
# the virtual group as its TP group. Data-parallel and pipeline groups of the grid exist once per TP index
# in the real run: V-1 clones each, created by every rank in the same order. The grid's slice/model groups
# and the world contain TP: extra ring latency. Pipeline sends and receives (deepspeed.runtime.pipe.p2p)
# are issued V times, asynchronously, and waited for together: the V TP ranks of a stage send at once.


def install_deepspeed(tensor_parallel_size):
    """Call after deepspeed.init_distributed() and before tp_model_init / PipelineModule."""
    if tensor_parallel_size != V:
        raise SystemExit(f"PHANTORA_VIRTUAL_TP={V} needs --tensor_parallel_size {V} (got {tensor_parallel_size})")
    from deepspeed.utils import groups
    from deepspeed.runtime.pipe import p2p, topology

    vg = _virtual_group()
    groups._TENSOR_MODEL_PARALLEL_GROUP = vg  # _init_tp_mesh_device returns early once this is set
    groups._MODEL_PARALLEL_GROUP = vg
    groups.get_tensor_model_parallel_src_rank = lambda: dist.get_rank()  # this process is TP rank 0

    orig_grid_init = topology.PipelineParallelGrid.__init__

    def grid_init(self, *a, **k):
        orig_grid_init(self, *a, **k)
        topo = self._topo
        lists = [tuple(g) for axis in ("data", "pipe") for g in topo.get_axis_comm_lists(axis) if len(g) > 1]
        created = {t: [dist.new_group(ranks=list(t)) for _ in range(V - 1)] for t in lists}
        for g in (getattr(self, "dp_proc_group", None), getattr(self, "pp_proc_group", None)):
            if isinstance(g, dist.ProcessGroup) and g.size() > 1:
                key = tuple(dist.get_process_group_ranks(g))
                if key in created:
                    _CLONES[id(g)] = created[key]
        for g in (getattr(self, "slice_proc_group", None), getattr(self, "ds_model_proc_group", None)):
            if isinstance(g, dist.ProcessGroup) and g.size() > 1 and id(g) not in _CLONES:
                _TP_INCLUSIVE.add(id(g))

    topology.PipelineParallelGrid.__init__ = grid_init

    orig_send, orig_recv = p2p.send, p2p.recv

    def batched(op, tensor, peer_rank):
        # the V copies in one NCCL group, so they run at the same time like the V TP ranks
        works = dist.batch_isend_irecv([dist.P2POp(op, tensor, peer_rank) for _ in range(V)])
        for w in works:
            w.wait()

    def send(tensor, dest_stage, async_op=False):
        if not p2p.can_send_recv():
            for _ in range(V):
                orig_send(tensor, dest_stage, async_op)
            return
        batched(dist.isend, tensor, p2p._grid.stage_to_global(stage_id=dest_stage))

    def recv(tensor, src_stage, async_op=False):
        if not p2p.can_send_recv():
            for _ in range(V):
                orig_recv(tensor, src_stage, async_op)
            return
        batched(dist.irecv, tensor, p2p._grid.stage_to_global(stage_id=src_stage))

    p2p.send, p2p.recv = send, recv
    _install_wrappers()
    # DeepSpeed's torch backend bound torch.distributed.all_gather_into_tensor / reduce_scatter_tensor at
    # init_distributed(), before the wrappers existed (used by the bf16 optimizer's parameter all-gather)
    from deepspeed.comm import comm as ds_comm
    for attr in ("all_gather_function", "reduce_scatter_function"):
        fn = getattr(ds_comm.cdb, attr, None)
        if fn is not None and not getattr(fn, "_phantora_vtp", False):
            setattr(ds_comm.cdb, attr, _wrap(fn))
    _TP_INCLUSIVE.add(id(dist.distributed_c10d._get_default_group()))
    print(f"[phantora_vtp] rank {dist.get_rank()}: DeepSpeed virtual TP={V} (1 process per TP group), "
          f"loopback {LOOPBACK_GBPS} Gbit/s, latency {BASE_US}+{HOP_US}/hop us", flush=True)
