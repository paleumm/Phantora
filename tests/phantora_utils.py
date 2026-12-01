import ctypes
import os
import time as _time
import weakref
import torch
from torch.profiler import (
    enable_function_tracer as _enable_function_tracer,
    disable_function_tracer as _disable_function_tracer,
)
import torch.nn.parameter
from torch.utils.data import Dataset

_PHANTORA_METADATA_PROCESS_GROUP_CACHE = {}


def get_phantora_metadata_process_group(group=None):
    """Return the cached Gloo process group for Phantora metadata messages."""
    import torch.distributed as dist

    if os.environ.get("PHANTORA") is None or not dist.is_initialized():
        return group
    if group is None:
        ranks = tuple(range(dist.get_world_size()))
    else:
        ranks = tuple(dist.get_process_group_ranks(group))
    if ranks not in _PHANTORA_METADATA_PROCESS_GROUP_CACHE:
        _PHANTORA_METADATA_PROCESS_GROUP_CACHE[ranks] = dist.new_group(list(ranks), backend="gloo")
    return _PHANTORA_METADATA_PROCESS_GROUP_CACHE[ranks]


if os.environ.get('PHANTORA') is None:
    def time() -> float:
        return _time.perf_counter()

    def time_pair() -> float:
        t = _time.perf_counter()
        return t, t
else:
    LIB = ctypes.CDLL('libcuda.so.1')
    _read_timer = LIB.read_timer
    LIB.get_time_double.restype = ctypes.c_double
    _get_time = LIB.get_time_double
    _perf_counter = _time.perf_counter

    def time() -> float:
        _read_timer()
        return _get_time()

    def time_pair() -> float:
        _read_timer()
        t = _get_time()
        t_wall = _perf_counter()
        return t, t_wall

    _time.perf_counter = time

    # seems cannot patch `assert_ints_same_as_other_ranks`
    # maybe due to decorator, but cannot reproduce in a mini example
    # patch `get_lst_from_rank0` instead
    try:
        def identity(x):
            return x
        import deepspeed.runtime.zero.utils
        deepspeed.runtime.zero.utils.get_lst_from_rank0 = identity
    except ImportError:
        pass

    # DTensor's OffsetBasedRNGTracker keeps the RNG state on the GPU
    # (`get_rng_state().to(device)`) and reads the philox offset back out of it.
    # Under Phantora, values round-tripped through GPU memory are arbitrary, so
    # the offset comes back non-multiple-of-4 and `set_rng_state` rejects it
    # ("offset must be a multiple of 4"), breaking FSDP2 (e.g. TorchTitan) weight
    # init. Keep the state on CPU so the real offset is read, and skip the
    # rank-0 state broadcast (a NCCL collective that moves no real data here).
    try:
        from torch.distributed.tensor import _random as _dtensor_random

        _orig_rng_tracker_init = _dtensor_random.OffsetBasedRNGTracker.__init__

        def _no_sync_rng_tracker_init(self, device_mesh, run_state_sync=True, *args, **kwargs):
            _orig_rng_tracker_init(self, device_mesh, False, *args, **kwargs)

        def _cpu_device_state(self):
            # Original returns `get_rng_state().to(self._device)`; drop the .to()
            # so the offset stays a real, CPU-side value under simulation.
            return self._device_handle.get_rng_state()

        _dtensor_random.OffsetBasedRNGTracker.__init__ = _no_sync_rng_tracker_init
        _dtensor_random.OffsetBasedRNGTracker._get_device_state = _cpu_device_state
    except (ImportError, AttributeError):
        pass


def install_phantora_deepspeed_patches() -> None:
    """Patch DeepSpeed PP tensor metadata exchange.

    Used by tests/test_deepspeed.py after deepspeed.init_distributed().

    Patch targets:
      - deepspeed.runtime.pipe.engine.PipelineEngine._send_tensor_meta
      - deepspeed.runtime.pipe.engine.PipelineEngine._recv_tensor_meta

    Original: allocate an int32 metadata tensor on self.device and send/recv it
    with deepspeed.runtime.pipe.p2p.
    Replacement: encode the same metadata layout on CPU and send/recv it through
    get_phantora_metadata_process_group().
    """
    if os.environ.get("PHANTORA") is None:
        return
    try:
        import torch.distributed as dist
        import deepspeed.runtime.bf16_optimizer as ds_bf16
        import deepspeed.runtime.pipe.engine as ds_engine
    except (ImportError, AttributeError):
        return

    get_phantora_metadata_process_group()

    # AutoTP (deepspeed.tp_model_init) syncs the RNG state over the TP group by round-tripping it through
    # GPU memory (get_rng_state().to(device), broadcast, set_rng_state(.cpu())). Under Phantora those values
    # are arbitrary, so set_rng_state can reject them ("offset must be a multiple of 4"), as with DTensor's
    # tracker above. Keep each rank's own (valid) state; the broadcast is still simulated.
    try:
        from deepspeed.runtime.tensor_parallel import tp_manager as _tp_manager
        from deepspeed.accelerator import get_accelerator as _get_acc

        _orig_tp_init = _tp_manager.TpTrainingManager.__init__

        def _tp_init_keep_rng(self, *args, **kwargs):
            acc = _get_acc()
            real_set = acc.set_rng_state
            acc.set_rng_state = lambda *a, **k: None
            try:
                _orig_tp_init(self, *args, **kwargs)
            finally:
                acc.set_rng_state = real_set

        _tp_manager.TpTrainingManager.__init__ = _tp_init_keep_rng
    except (ImportError, AttributeError):
        pass

    def _positive_norm(norm):
        # Under payload-free simulation the gradient norm is garbage: it comes
        # from a GPU tensor whose value is arbitrary and unstable across reads
        # (kernels never execute). torch.where/clamp can't fix it -- they run as
        # no-op CUDA kernels and return garbage too. Read the value on the host
        # and return a *stable host scalar*: a positive constant when the sample
        # is non-positive or non-finite, otherwise the sampled float itself --
        # NOT the tensor. Returning the tensor would let DeepSpeed's
        # `assert norm > 0` re-read it and see a different (possibly non-positive)
        # garbage value, so the assert fails nondeterministically. The magnitude
        # is meaningless here and gradient clipping is disabled, so it doesn't
        # matter.
        value = norm.item() if torch.is_tensor(norm) else float(norm)
        if value > 0.0 and value not in (float("inf"), float("-inf")):
            return value
        return 1.0

    if not getattr(ds_bf16.get_global_norm_of_tensors, "_phantora_positive_norm", False):
        # Patch target: deepspeed.runtime.bf16_optimizer.get_global_norm_of_tensors.
        # Original: may return zero when Phantora does not preserve gradient values.
        # Replacement: keep the original norm unless it is non-positive.
        _orig_get_global_norm_of_tensors = ds_bf16.get_global_norm_of_tensors

        def get_global_norm_of_tensors(*args, **kwargs):
            return _positive_norm(_orig_get_global_norm_of_tensors(*args, **kwargs))

        get_global_norm_of_tensors._phantora_positive_norm = True
        ds_bf16.get_global_norm_of_tensors = get_global_norm_of_tensors

    if not getattr(ds_bf16.get_norm_with_moe_layers, "_phantora_positive_norm", False):
        # Patch target: deepspeed.runtime.bf16_optimizer.get_norm_with_moe_layers.
        # Original: may return zero after combining MoE/non-MoE norms.
        # Replacement: keep the original norm unless it is non-positive.
        _orig_get_norm_with_moe_layers = ds_bf16.get_norm_with_moe_layers

        def get_norm_with_moe_layers(*args, **kwargs):
            return _positive_norm(_orig_get_norm_with_moe_layers(*args, **kwargs))

        get_norm_with_moe_layers._phantora_positive_norm = True
        ds_bf16.get_norm_with_moe_layers = get_norm_with_moe_layers

    PipelineEngine = ds_engine.PipelineEngine
    if getattr(PipelineEngine, "_phantora_cpu_meta", False):
        return

    # Helper mirrors DeepSpeed's original metadata layout:
    # [kind, dtype_id, ndims, *shape] for tensors and
    # [kind=2, num_tensors, dtype_id, ndims, *shape, ...] for tuples.
    def _meta_list(self, buffer):
        if isinstance(buffer, torch.Tensor):
            return [0, self.DTYPE_TO_ID[buffer.dtype], len(buffer.size()), *buffer.size()]
        if isinstance(buffer, tuple):
            meta = [2, len(buffer)]
            for tensor in buffer:
                meta.extend([self.DTYPE_TO_ID[tensor.dtype], len(tensor.size()), *tensor.size()])
            return meta
        raise NotImplementedError(f"Could not send meta type {type(buffer)}")

    def _send_tensor_meta(self, buffer, recv_stage):
        meta = _meta_list(self, buffer)
        assert len(meta) <= ds_engine.TENSOR_META_SIZE
        meta_buffer = torch.zeros(ds_engine.TENSOR_META_SIZE, dtype=torch.int32)
        meta_buffer[:len(meta)] = torch.tensor(meta, dtype=torch.int32)
        dist.send(
            meta_buffer,
            dst=self.grid.stage_to_global(stage_id=recv_stage),
            group=get_phantora_metadata_process_group(),
        )

    def _recv_tensor_meta(self, send_stage):
        meta_buffer = torch.empty(ds_engine.TENSOR_META_SIZE, dtype=torch.int32)
        dist.recv(
            meta_buffer,
            src=self.grid.stage_to_global(stage_id=send_stage),
            group=get_phantora_metadata_process_group(),
        )
        recv_type = meta_buffer[0].item()
        if recv_type == 0:
            dtype = self.ID_TO_DTYPE[meta_buffer[1].item()]
            ndims = meta_buffer[2].item()
            shape = meta_buffer[3:3 + ndims].tolist()
            return self._allocate_or_extend_buffers(0, shape, dtype)
        if recv_type in (1, 2):
            buffers, offset = [], 2
            for idx in range(meta_buffer[1].item()):
                dtype = self.ID_TO_DTYPE[meta_buffer[offset].item()]
                ndims = meta_buffer[offset + 1].item()
                shape = meta_buffer[offset + 2:offset + 2 + ndims].tolist()
                offset += 2 + ndims
                buffers.append(self._allocate_or_extend_buffers(idx, shape, dtype))
            return tuple(buffers) if recv_type == 2 else buffers
        raise NotImplementedError(f"Could not receive type {recv_type}")

    # Only PipelineEngine metadata helpers are patched here.
    PipelineEngine._send_tensor_meta = _send_tensor_meta
    PipelineEngine._recv_tensor_meta = _recv_tensor_meta
    PipelineEngine._phantora_cpu_meta = True


def install_phantora_torchtitan_moe_patches() -> None:
    """Make TorchTitan (>=0.2.0) MoE runnable under Phantora's payload-free sim.

    Must run BEFORE the model is built (the dispatch hook and GroupedExperts are
    captured at parallelize/build time). Call from tests/test_torchtitan.py at
    import. No-op for dense models / non-MoE runs.

    Three patches, all assuming experts are LOAD BALANCED (uniform tokens/expert):

    1. Force GroupedExperts off the triton grouped-GEMM path. GroupedExperts.forward
       branches on ``self.use_grouped_mm``; the grouped-mm kernel is a triton GEMM
       whose compiled runtime needs CUDA driver symbols (cuFuncSetAttribute, ...) the
       Phantora stub does not export -> ImportError. The for-loop path uses plain
       torch matmul that Phantora already simulates.

    2. Replace ``ExpertParallel._token_dispatch``'s split sizing. The real code
       derives the expert all-to-all splits from ``num_tokens_per_expert`` (per-expert
       routing counts); under simulation those GPU values are garbage and ``.tolist()``
       of the derived splits yields garbage sizes -> the all-to-all allocates
       astronomically (OOM). Instead size the splits analytically from the real shape
       ``routed_input.shape[0]`` (each of ``num_experts`` experts gets ``total //
       num_experts``), as uniform Python int lists. The all-to-all itself still runs.

    3. Reproduce torchtitan's ``_permute`` analytically (``_analytic_permute``). The
       real one calls ``generate_permute_indices`` (another triton kernel) and does
       ``.item()``/``.tolist()`` on GPU count tensors (garbage); the analytic version
       builds the permutation on CPU from the load-balanced counts and returns the
       per-expert sizes on CPU so the for-loop expert path's ``.tolist()`` is real.

    (torchtitan's own --training.debug_moe_force_load_balance is not enough: it
    balances the assignment but the counts are still read from garbage GPU tensors.)
    """
    if os.environ.get("PHANTORA") is None:
        return
    try:
        import torchtitan.distributed.expert_parallel as ep_mod
        from torchtitan.distributed.expert_parallel import ExpertParallel
    except (ImportError, AttributeError):
        return
    if getattr(ExpertParallel, "_phantora_balanced", False):
        return

    # Force the for-loop expert path instead of the triton grouped-GEMM path.
    # GroupedExperts.forward branches on self.use_grouped_mm; the grouped-mm
    # kernel is a triton GEMM whose compiled runtime needs CUDA driver symbols
    # (cuFuncSetAttribute, ...) the Phantora stub does not export -> ImportError.
    # The for-loop path uses plain torch bmm/matmul that Phantora already
    # simulates. Wrap GroupedExperts.__init__ to clear the flag post-init.
    try:
        from torchtitan.models.moe.moe import GroupedExperts
        if not getattr(GroupedExperts, "_phantora_no_grouped_mm", False):
            _orig_ge_init = GroupedExperts.__init__

            def _ge_init(self, *a, **kw):
                _orig_ge_init(self, *a, **kw)
                self.use_grouped_mm = False

            GroupedExperts.__init__ = _ge_init
            GroupedExperts._phantora_no_grouped_mm = True
    except (ImportError, AttributeError):
        pass

    # Round-up helper (matches torchtitan.tools.utils._round_up) without importing
    # so the shim works regardless of internal moves.
    def _round_up(x, m):
        return ((x + m - 1) // m) * m

    def _analytic_permute(x, ep_degree, num_local_experts, per_expert):
        """Reproduce torchtitan's _permute analytically for the load-balanced
        case, avoiding generate_permute_indices (a triton kernel that needs CUDA
        driver symbols the Phantora stub lacks) AND avoiding any .item()/.tolist()
        on GPU tensors (garbage under payload-free sim).

        Mirrors torchtitan.models.moe.utils._permute + generate_permute_indices
        with all per-(rank,expert) token counts equal to ``per_expert``.
        """
        import torchtitan.models.moe.utils as _mu
        align = _mu.TOKEN_GROUP_ALIGN_SIZE_M
        num_ranks = ep_degree
        experts_per_rank = num_local_experts
        # vstack a zero row (target for -1 / padding indices), as _permute does.
        x = torch.vstack((x, x.new_zeros((x.shape[-1]))))
        input_shape = x.shape
        orig_rows = x.shape[0] - 1  # == num_experts * per_expert
        padded_max_len = _round_up(orig_rows + experts_per_rank * align, align)
        # m_sizes: per local expert, total tokens summed over ranks, padded to align.
        total_per_local = max(num_ranks * per_expert, align)
        m_size_val = _round_up(total_per_local, align)
        # CPU tensor so the for-loop expert path can .tolist() real values.
        m_sizes = torch.full((experts_per_rank,), m_size_val, dtype=torch.int32)
        # Build permuted_indices on CPU (real values), then move to x.device.
        permuted_indices = torch.full((padded_max_len,), -1, dtype=torch.int64)
        for e in range(experts_per_rank):
            write_start = e * m_size_val
            for r in range(num_ranks):
                i = r * experts_per_rank + e
                start_index = i * per_expert
                end = min(write_start + per_expert, padded_max_len)
                if end > write_start:
                    n = end - write_start
                    permuted_indices[write_start:end] = torch.arange(
                        start_index, start_index + n, dtype=torch.int64
                    )
                write_start += per_expert
        permuted_indices = permuted_indices.to(x.device)
        x = x[permuted_indices, :]
        return input_shape, x, permuted_indices, m_sizes

    def _balanced_token_dispatch(self, mod, inputs, device_mesh):
        routed_input, num_tokens_per_expert = inputs
        ep_degree = device_mesh.shape[0]
        num_experts = num_tokens_per_expert.shape[0]
        num_local_experts = num_experts // ep_degree
        total_routed = routed_input.shape[0]  # real shape (num_tokens * top_k locally)
        per_expert = total_routed // num_experts
        # Uniform, load-balanced splits as Python int lists (sum == total_routed
        # when total_routed is divisible by num_experts, which holds under balance).
        self.input_splits = [num_local_experts * per_expert] * ep_degree
        self.output_splits = [num_local_experts * per_expert] * ep_degree
        routed_input = ep_mod.all_to_all_single_autograd(
            routed_input, self.output_splits, self.input_splits, device_mesh.get_group()
        )
        (
            self.input_shape,
            routed_input,
            self.permuted_indices,
            num_tokens_per_expert_group,
        ) = _analytic_permute(
            routed_input, ep_degree, num_local_experts, per_expert
        )
        return routed_input, num_tokens_per_expert_group

    ExpertParallel._token_dispatch = _balanced_token_dispatch
    ExpertParallel._phantora_balanced = True


def install_phantora_torchtitan_patches() -> None:
    """Patch TorchTitan PP shape-inference metadata exchange.

    Used by tests/test_torchtitan.py before constructing TorchTitan Trainer.

    Patch targets:
      - torchtitan.distributed.utils.init_distributed
      - torchtitan.models.llama3.infra.pipeline.PipelineStage

    Original: PipelineStage._shape_inference sends/receives meta shapes with
    dist.send_object_list/recv_object_list using group=self.group,
    device=self.device, and use_batch=True.
    Replacement: create a CPU/Gloo group after init_distributed(), then replace
    TorchTitan's imported PipelineStage with a subclass whose _shape_inference
    sends/receives the same objects through get_phantora_metadata_process_group().
    """
    if os.environ.get("PHANTORA") is None:
        return
    try:
        import torch.distributed as dist
        import torch.distributed.pipelining.stage as stage_mod
        from torch.distributed.pipelining import PipelineStage
        import torchtitan.distributed.utils as tt_dist_utils
        import torchtitan.models.llama3.infra.pipeline as tt_pipeline
    except (ImportError, AttributeError):
        return

    if not getattr(tt_dist_utils.init_distributed, "_phantora_cpu_meta", False):
        # Original init_distributed initializes the default process group.
        # Replacement calls it first, then creates the CPU group used below.
        _orig_init_distributed = tt_dist_utils.init_distributed

        def _init_distributed_with_cpu_group(*args, **kwargs):
            result = _orig_init_distributed(*args, **kwargs)
            get_phantora_metadata_process_group()
            return result

        _init_distributed_with_cpu_group._phantora_cpu_meta = True
        tt_dist_utils.init_distributed = _init_distributed_with_cpu_group

    if getattr(tt_pipeline.PipelineStage, "_phantora_cpu_meta", False):
        return

    class CpuMetaPipelineStage(PipelineStage):
        _phantora_cpu_meta = True

        def _shape_inference(self, args, kwargs=None):
            # Original: recv/send object-list metadata with self.group/self.device.
            # Replacement: recv/send the same metadata with get_phantora_metadata_process_group().
            if kwargs is None:
                kwargs = {}
            if self.is_first or self.stage_index_to_group_rank[self.stage_index - 1] == self.group_rank:
                args = stage_mod.tree_map_only(torch.Tensor, lambda x: x.to("meta"), args)
            else:
                objects = [None]
                pp_group = self.group or dist.distributed_c10d._get_default_group()
                dist.recv_object_list(
                    objects,
                    src=dist.get_global_rank(
                        pp_group,
                        self.stage_index_to_group_rank[self.stage_index - 1],
                    ),
                    group=get_phantora_metadata_process_group(),
                )
                args = objects[0]

            self.inputs_meta = args
            real_args = stage_mod.tree_map_only(
                torch.Tensor,
                lambda x: torch.zeros_like(x, device=self.device),
                args,
            )
            with torch.no_grad():
                outputs = self.submod(*real_args, **kwargs)
            if isinstance(outputs, torch.Tensor):
                outputs = [outputs]
            outputs_meta = tuple(
                stage_mod.tree_map_only(torch.Tensor, lambda x: x.to("meta"), outputs)
            )
            self._configure_outputs_meta(outputs_meta)

            if self.is_last or self.stage_index_to_group_rank[self.stage_index + 1] == self.group_rank:
                return outputs_meta

            pp_group = self.group or dist.distributed_c10d._get_default_group()
            dist.send_object_list(
                [outputs_meta],
                dst=dist.get_global_rank(
                    pp_group,
                    self.stage_index_to_group_rank[self.stage_index + 1],
                ),
                group=get_phantora_metadata_process_group(),
            )
            return tuple()

    tt_pipeline.PipelineStage = CpuMetaPipelineStage


_MOE_LAYER_IDS = {}


def _phantora_moe_counts(dispatcher, num_tokens, topk, ne):
    """Tokens each EP rank routes to each expert, or None for uniform routing.

    Set PHANTORA_MOE_ROUTING=zipf:<s> (e.g. zipf:1.2) for skewed routing: expert
    popularity follows Zipf(s) over a per-layer random ranking (seeded by
    PHANTORA_MOE_SEED, default 0), the same on every rank, so all ranks agree on the
    all-to-all sizes. Each expert gets at most `num_tokens` (a token picks an expert
    at most once). Counts are multiples of PHANTORA_MOE_QUANTUM (default 64) and stay
    fixed across steps, so they add a bounded set of new kernel shapes. -> list[ne].
    """
    spec = os.environ.get("PHANTORA_MOE_ROUTING", "uniform")
    if not spec.startswith("zipf:"):
        return None
    import random
    s = float(spec.split(":", 1)[1])
    seed = int(os.environ.get("PHANTORA_MOE_SEED", "0"))
    q = max(1, int(os.environ.get("PHANTORA_MOE_QUANTUM", "64")))
    layer = _MOE_LAYER_IDS.setdefault(id(dispatcher), len(_MOE_LAYER_IDS))
    order = list(range(ne))
    random.Random(seed * 1000003 + layer).shuffle(order)
    w = [0.0] * ne
    for k, e in enumerate(order):
        w[e] = 1.0 / (k + 1) ** s
    total, cap = num_tokens * topk, num_tokens
    # water-filling: proportional shares, capped at `cap`, remainder redistributed
    alloc, free = [0.0] * ne, set(range(ne))
    left = float(total)
    while left > 1e-9 and free:
        ws = sum(w[e] for e in free)
        over = False
        for e in list(free):
            share = left * w[e] / ws
            if alloc[e] + share >= cap:
                left -= cap - alloc[e]
                alloc[e] = cap
                free.discard(e)
                over = True
        if not over:
            for e in free:
                alloc[e] += left * w[e] / ws
            left = 0.0
    # quantise to multiples of q, keeping the exact total
    counts = [int(a // q) * q for a in alloc]
    rest = total - sum(counts)
    for e in sorted(range(ne), key=lambda e: alloc[e] - counts[e], reverse=True):
        if rest <= 0:
            break
        add = min(q, rest, cap - counts[e])
        counts[e] += add
        rest -= add
    i = 0
    while rest > 0 and i < ne:  # leftovers smaller than q
        e = order[i]
        add = min(rest, cap - counts[e])
        counts[e] += add
        rest -= add
        i += 1
    return counts


def install_phantora_megatron_moe_patches() -> None:
    """Make Megatron-core MoE runnable under Phantora's payload-free simulation.

    Used by tests/test_megatron.py when num_moe_experts is set. Assumes experts are
    LOAD BALANCED (each rank routes an equal share of tokens to every expert).

    Under simulation the GPU kernels never actually run, so *values* read back from
    any GPU tensor are garbage. MoE is the first path whose control flow depends on
    tensor values (the router decides token->expert; the dispatch counts, all-to-all
    split sizes and permutation index sets are all derived from that). The fix does
    NOT try to compute a correct routing on the GPU (impossible here); instead it
    makes the *shapes* analytic and correct — which is all the simulator needs,
    since PyTorch still computes output shapes on the CPU from input numel while the
    kernel data stays garbage. Megatron's collective calls themselves are untouched.

    Three patches:
      1. Bind ``moe_utils.te_general_gemm = None``: megatron-core 0.13.1 references
         it in the router gating without guarding on HAVE_TE, raising NameError when
         Transformer Engine is absent. With it None the router uses the torch GEMM.
      2. ``moe_utils.permute`` (and the copy imported into ``token_dispatcher``):
         the real code builds ``sorted_indices`` via ``masked_select`` of the
         garbage routing map, so its length is garbage and the following
         ``index_select`` allocates a multi-TB tensor. When ``num_out_tokens`` is
         known (dropless => num_tokens*topk), build ``sorted_indices`` with exactly
         that length instead (values irrelevant; only the shape drives the
         simulated permute).
      3. ``MoEAlltoAllTokenDispatcher.preprocess``: it derives input/output splits
         and per-expert counts from the garbage routing map and a count gather.
         Run the original (keeps those kernels in the timeline) but overwrite the
         split/count attributes with the analytic uniform values implied by load
         balancing, as real CPU tensors, so the expert all-to-all and the second
         permutation are sized correctly. The all-to-all itself is still simulated.
    """
    if os.environ.get("PHANTORA") is None:
        return
    try:
        import megatron.core.transformer.moe.moe_utils as moe_utils
        import megatron.core.transformer.moe.token_dispatcher as token_dispatcher
        from megatron.core.transformer.moe.token_dispatcher import (
            MoEAlltoAllTokenDispatcher,
        )
    except (ImportError, AttributeError):
        return

    # (1) Transformer-Engine-absence shim for the router gating GEMM.
    if not hasattr(moe_utils, "te_general_gemm"):
        moe_utils.te_general_gemm = None

    # (2) Correct-length permutation index set (shape, not values).
    if not getattr(moe_utils, "_phantora_permute_patched", False):
        _orig_permute = moe_utils.permute

        def _phantora_permute(
            tokens, routing_map, probs=None, num_out_tokens=None,
            fused=False, drop_and_pad=False,
        ):
            if fused or drop_and_pad or num_out_tokens is None:
                return _orig_permute(
                    tokens, routing_map, probs, num_out_tokens, fused, drop_and_pad
                )
            n_out = int(num_out_tokens)
            # Right length, on the right device; contents are irrelevant under
            # payload-free simulation (the index_select kernel never really runs).
            sorted_indices = torch.empty(n_out, dtype=torch.long, device=tokens.device)
            permuted_input = tokens.index_select(0, sorted_indices)
            # permuted_probs must stay connected to `probs` in the autograd graph so
            # the router gating weight still receives a gradient (else Megatron's DDP
            # bucket asserts "grad not available"). n_out = num_tokens*topk <= probs
            # .numel() (topk <= num_experts), so a flattened slice has the right shape.
            permuted_probs = None if probs is None else probs.reshape(-1)[:n_out]
            return permuted_input, permuted_probs, sorted_indices

        moe_utils.permute = _phantora_permute
        # token_dispatcher imported `permute` into its own namespace.
        if hasattr(token_dispatcher, "permute"):
            token_dispatcher.permute = _phantora_permute
        moe_utils._phantora_permute_patched = True

    # (3) Analytic uniform dispatch metadata.
    if not getattr(MoEAlltoAllTokenDispatcher, "_phantora_balanced", False):
        _orig_preprocess = MoEAlltoAllTokenDispatcher.preprocess

        def _phantora_preprocess(self, routing_map):
            # Run the original for timeline fidelity (count gather etc.), then
            # overwrite the garbage-derived sizes with the load-balanced values.
            tokens_per_expert = _orig_preprocess(self, routing_map)
            num_tokens = routing_map.size(0)
            topk = self.config.moe_router_topk
            routed = num_tokens * topk
            ne, nle = self.num_experts, self.num_local_experts
            ep, tp = self.ep_size, self.tp_size
            counts = _phantora_moe_counts(self, num_tokens, topk, ne)
            if counts is not None and tp > 1:
                import warnings
                warnings.warn("PHANTORA_MOE_ROUTING: skewed routing needs TP=1; using uniform")
                counts = None
            if counts is not None:
                # Skewed routing (EP only). Every rank routes with the same per-expert
                # counts; rank j hosts experts [j*nle, (j+1)*nle).
                r = self.ep_group.rank()
                mine = counts[r * nle:(r + 1) * nle]
                dev, long = self.permute_idx_device, torch.long
                self.num_out_tokens = routed
                if ep > 1:
                    self.input_splits = [sum(counts[j * nle:(j + 1) * nle]) for j in range(ep)]
                    self.output_splits = [sum(mine)] * ep
                    self.output_splits_tp = None
                    self.num_global_tokens_per_local_expert = torch.tensor(
                        [mine] * ep, dtype=long, device=dev)
                    return torch.tensor([c * ep for c in mine], dtype=long, device="cpu")
                self.num_global_tokens_per_local_expert = torch.tensor(counts, dtype=long, device=dev)
                return torch.tensor(counts, dtype=long, device="cpu")
            per_expert = routed // ne  # tokens this rank sends to each expert
            dev = self.permute_idx_device
            long = torch.long
            self.num_out_tokens = routed
            if ep > 1 or tp > 1:
                # input_splits/output_splits are consumed by dist.all_to_all_single,
                # which requires List[int] (the dispatcher's DtoH helper only numpy-
                # ifies CUDA tensors; our CPU values must already be the final form).
                # Under load balance every rank is identical => symmetric all-to-all.
                self.input_splits = [per_expert * nle] * ep
                self.output_splits = [per_expert * nle] * ep
                # output_splits_tp sizes the TP all-gather in dispatch_postprocess;
                # it must sum to tp*ep*nle*per_expert (== num_global_tokens_per_local_expert
                # sum) so the gathered tensor matches the subsequent sort_chunks split.
                # Megatron: output_splits_tp[i] = sum_ep num_global_tokens_per_rank = ep*nle*per_expert.
                # Has .tolist() called on it -> keep it array-like (numpy).
                self.output_splits_tp = (
                    None if tp == 1
                    else torch.full((tp,), ep * nle * per_expert, dtype=long).numpy()
                )
                # [tp*ep, num_local_experts]: tokens each sender group sends to
                # each of this rank's local experts.
                self.num_global_tokens_per_local_expert = torch.full(
                    (tp * ep, nle), per_expert, dtype=long, device=dev
                )
                tokens_per_expert = torch.full(
                    (nle,), per_expert * tp * ep, dtype=long, device="cpu"
                )
            else:
                self.num_global_tokens_per_local_expert = torch.full(
                    (ne,), per_expert, dtype=long, device=dev
                )
                tokens_per_expert = torch.full((ne,), per_expert, dtype=long, device="cpu")
            return tokens_per_expert

        MoEAlltoAllTokenDispatcher.preprocess = _phantora_preprocess
        MoEAlltoAllTokenDispatcher._phantora_balanced = True

    # (4) EP+TP requires sequence parallelism, but the torch LayerNorm/RMSNorm
    # fallback (used without Apex/TE) asserts it "does not support sequence
    # parallel" in WrappedTorchNorm.__new__. The assert is conservative: the norm
    # is per-token over the hidden dim and is SP-agnostic (SP's comms live in the
    # surrounding linear layers). Let it build by clearing config.sequence_parallel
    # just for construction, then restoring it. No-op when SP is off (dense/EP=1).
    try:
        from megatron.core.transformer.torch_norm import WrappedTorchNorm
    except (ImportError, AttributeError):
        WrappedTorchNorm = None
    if WrappedTorchNorm is not None and not getattr(
        WrappedTorchNorm, "_phantora_sp_ok", False
    ):
        _orig_norm_new = WrappedTorchNorm.__new__

        def _phantora_norm_new(cls, config, *args, **kwargs):
            sp = config.sequence_parallel
            config.sequence_parallel = False
            try:
                return _orig_norm_new(cls, config, *args, **kwargs)
            finally:
                config.sequence_parallel = sp

        WrappedTorchNorm.__new__ = staticmethod(_phantora_norm_new)
        WrappedTorchNorm._phantora_sp_ok = True


# sha256 of inspect.getsource(...) for the gpt-oss methods the balanced-routing patch below
# replaces or relies on, in transformers 4.56.2 (the version baked into phantora:latest).
_GPT_OSS_EXPECTED_TRANSFORMERS = "4.56.2"
_GPT_OSS_SOURCE_SHA256 = {
    "GptOssExperts.forward": "6baacabc7811e4b4aaccd66bf16dfa4c122d51dff59632a2756829a4c9226b05",
    "GptOssTopKRouter.forward": "0fc4e3dbb960709660c2bf7e3bb59732dd04b82c2de9a02864d33bbe56225493",
    "GptOssMLP.forward": "295a8de8c678f3440e9d28185f4150835cf09a19cd1a2ed626a86c4f2498d4b2",
}
_GPT_OSS_EXPERT_ATTRS = ("num_experts", "hidden_size", "gate_up_proj", "gate_up_proj_bias",
                         "down_proj", "down_proj_bias", "alpha", "limit")


class PhantoraGptOssPatchError(RuntimeError):
    """The gpt-oss balanced-routing patch cannot be applied; the run must not continue."""


_GPT_OSS_EXPERT_IMPLS = ("grouped", "hf_loop")


def install_phantora_gpt_oss_patches(experts: str = "grouped") -> None:
    """Simulate HF gpt-oss MoE with balanced top-k routing (each expert gets a fixed token share).

    Used by tests/test_deepspeed.py when --model gpt_oss. Must run before the model is built.

    Why: in training mode, transformers' ``GptOssExperts.forward`` (4.56.2) loops over the
    experts the router hit: ``one_hot(router_indices)``, ``.nonzero()`` for the hit experts,
    ``torch.where`` for each expert's tokens -- sizes that come from tensor values, which are
    garbage under payload-free simulation. (The earlier patch switched the experts to
    transformers' inference path, which computes every expert for every token: num_experts /
    top_k times the real expert work, 8x for gpt-oss-20b.)

    Both options fix the routing up front to perfect balance, like the Megatron MoE patch
    above: each token goes to ``top_k`` experts, so each of the ``num_experts`` experts
    processes exactly ``num_tokens * top_k / num_experts`` tokens. Shapes come from the input
    shapes alone; no tensor value is read and no control flow depends on one. ``experts``
    picks how the expert computation is expressed:
      - ``"grouped"`` (default): a rewritten grouped-matmul expert layer, NOT stock
        transformers. All experts at once on equal-size token groups ``[num_experts,
        tokens_per_expert, hidden]``: gather, bmm + bias, clamp/sigmoid GLU, bmm + bias, scale
        by the routing weight, ``index_add_`` into the output -- the way a grouped-GEMM MoE
        kernel (MegaBlocks, ``torch._grouped_mm``) computes equal-size groups.
      - ``"hf_loop"``: stock transformers 4.56.2's training loop, op for op: per expert,
        gather its tokens, gate_up matmul + bias, GLU, down matmul + bias, routing weight,
        ``index_add_``. Its backward indexes the stacked expert weights per expert, so every
        expert produces a zero-filled gradient the size of the whole weight stack and the 32 of
        them are summed; that is most of its cost, and it is what the stock code really does.
    Not reproduced by either (their cost is not charged): the routing bookkeeping kernels on
    small integer tensors (``one_hot``, ``permute``, ``sum``, ``greater``, ``nonzero``, the
    per-expert ``torch.where``) and the host syncs they cause.

    Fails loudly (``PhantoraGptOssPatchError``, never computing all experts) when the
    precondition does not hold: transformers' gpt-oss code is missing or differs from the
    4.56.2 source the replacement mirrors, the experts module lacks an expected attribute,
    the routing tensors have unexpected shapes, ``num_tokens * top_k`` is not divisible by
    ``num_experts``, or the experts run in eval mode (transformers' eval path computes every
    expert for every token; simulating it is not supported here). An unknown ``experts``
    value raises ``ValueError``.
    """
    if experts not in _GPT_OSS_EXPERT_IMPLS:
        raise ValueError(f"install_phantora_gpt_oss_patches: experts={experts!r}, expected one of "
                         f"{_GPT_OSS_EXPERT_IMPLS}")
    if os.environ.get("PHANTORA") is None:
        return
    import hashlib
    import inspect
    try:
        import transformers
        from transformers.models.gpt_oss import modeling_gpt_oss as gpt_oss
    except ImportError as e:
        raise PhantoraGptOssPatchError(
            "gpt-oss balanced routing: cannot import transformers.models.gpt_oss.modeling_gpt_oss "
            f"(expected transformers {_GPT_OSS_EXPECTED_TRANSFORMERS})"
        ) from e
    installed = getattr(getattr(gpt_oss, "GptOssExperts", None), "_phantora_balanced", None)
    if installed:
        if installed != experts:
            raise PhantoraGptOssPatchError(
                f"gpt-oss balanced routing: already installed with experts={installed!r}, "
                f"asked for {experts!r}"
            )
        return  # already installed (the sources were checked then)
    for qualname, want in _GPT_OSS_SOURCE_SHA256.items():
        cls_name, meth = qualname.split(".")
        cls = getattr(gpt_oss, cls_name, None)
        if cls is None or not hasattr(cls, meth):
            raise PhantoraGptOssPatchError(
                f"gpt-oss balanced routing: transformers.models.gpt_oss.modeling_gpt_oss.{qualname} not "
                f"found (expected transformers {_GPT_OSS_EXPECTED_TRANSFORMERS}, found "
                f"{transformers.__version__})"
            )
        got = hashlib.sha256(inspect.getsource(getattr(cls, meth)).encode()).hexdigest()
        if got != want:
            raise PhantoraGptOssPatchError(
                f"gpt-oss balanced routing: source of {qualname} differs from transformers "
                f"{_GPT_OSS_EXPECTED_TRANSFORMERS}, which the replacement mirrors (sha256 {got}, expected "
                f"{want}; installed transformers {transformers.__version__}). Re-check the expert loop "
                f"and update phantora_utils.install_phantora_gpt_oss_patches."
            )
    GptOssExperts = gpt_oss.GptOssExperts

    def _balanced_experts_forward(
        self: torch.nn.Module,
        hidden_states: torch.Tensor,
        router_indices: torch.Tensor | None = None,
        routing_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        missing = [a for a in _GPT_OSS_EXPERT_ATTRS if not hasattr(self, a)]
        if missing:
            raise PhantoraGptOssPatchError(
                f"gpt-oss balanced routing: GptOssExperts has no attribute(s) {missing}"
            )
        if not self.training:
            raise PhantoraGptOssPatchError(
                "gpt-oss balanced routing: GptOssExperts.forward called in eval mode. transformers' "
                "eval path computes every expert for every token; only training (balanced top-k "
                "routing) is simulated."
            )
        if router_indices is None or routing_weights is None:
            raise PhantoraGptOssPatchError(
                "gpt-oss balanced routing: GptOssExperts.forward needs router_indices and "
                "routing_weights (as GptOssMLP.forward passes them)"
            )
        num_experts: int = self.num_experts
        hidden: int = self.hidden_size
        batch_size = hidden_states.shape[0]
        if hidden_states.shape[-1] != hidden or hidden_states.numel() % hidden != 0:
            raise PhantoraGptOssPatchError(
                f"gpt-oss balanced routing: hidden_states shape {tuple(hidden_states.shape)}, expected "
                f"(..., {hidden})"
            )
        num_tokens = hidden_states.numel() // hidden
        if router_indices.dim() != 2 or router_indices.shape[0] != num_tokens:
            raise PhantoraGptOssPatchError(
                f"gpt-oss balanced routing: router_indices shape {tuple(router_indices.shape)}, expected "
                f"({num_tokens}, top_k)"
            )
        top_k = router_indices.shape[1]
        if not 1 <= top_k <= num_experts:
            raise PhantoraGptOssPatchError(
                f"gpt-oss balanced routing: top_k={top_k} outside [1, num_experts={num_experts}]"
            )
        if tuple(routing_weights.shape) != (num_tokens, num_experts):
            raise PhantoraGptOssPatchError(
                f"gpt-oss balanced routing: routing_weights shape {tuple(routing_weights.shape)}, "
                f"expected ({num_tokens}, {num_experts})"
            )
        if (num_tokens * top_k) % num_experts != 0:
            raise PhantoraGptOssPatchError(
                f"gpt-oss balanced routing: num_tokens*top_k = {num_tokens}*{top_k} is not divisible "
                f"by num_experts={num_experts}, so experts cannot get equal token shares"
            )
        per_expert = num_tokens * top_k // num_experts

        hidden_states = hidden_states.reshape(-1, hidden)  # (num_tokens, hidden)
        if experts == "grouped":
            return _grouped_experts(self, hidden_states, routing_weights, batch_size, per_expert)
        next_states = torch.zeros_like(hidden_states, dtype=hidden_states.dtype, device=hidden_states.device)
        # One index tensor of the right length, shared by all experts. Its contents are
        # never read on the host and the gather/scatter kernels never run, so only its
        # shape matters (same approach as the Megatron permute patch above).
        token_idx = torch.empty(per_expert, dtype=torch.long, device=hidden_states.device)
        for expert_idx in range(num_experts):
            # Body copied from transformers 4.56.2 GptOssExperts.forward (training path).
            current_state = hidden_states[token_idx]
            gate_up = current_state @ self.gate_up_proj[expert_idx] + self.gate_up_proj_bias[expert_idx]
            gate, up = gate_up[..., ::2], gate_up[..., 1::2]
            gate = gate.clamp(min=None, max=self.limit)
            up = up.clamp(min=-self.limit, max=self.limit)
            glu = gate * torch.sigmoid(gate * self.alpha)
            gated_output = (up + 1) * glu
            out = gated_output @ self.down_proj[expert_idx] + self.down_proj_bias[expert_idx]
            weighted_output = out * routing_weights[token_idx, expert_idx, None]
            next_states.index_add_(0, token_idx, weighted_output.to(hidden_states.dtype))
        return next_states.view(batch_size, -1, hidden)

    def _grouped_experts(
        self: torch.nn.Module,
        hidden_states: torch.Tensor,
        routing_weights: torch.Tensor,
        batch_size: int,
        per_expert: int,
    ) -> torch.Tensor:
        # All experts at once on equal-size token groups: [E, per_expert, hidden]. Index
        # contents are irrelevant under simulation (only shapes are), as in the loop above.
        num_experts: int = self.num_experts
        hidden: int = self.hidden_size
        dev = hidden_states.device
        routed = num_experts * per_expert  # == num_tokens * top_k
        token_idx = torch.empty(routed, dtype=torch.long, device=dev)
        expert_ids = torch.empty(routed, dtype=torch.long, device=dev)
        current_state = hidden_states[token_idx].view(num_experts, per_expert, hidden)
        gate_up = torch.bmm(current_state, self.gate_up_proj) + self.gate_up_proj_bias[..., None, :]
        gate, up = gate_up[..., ::2], gate_up[..., 1::2]
        gate = gate.clamp(min=None, max=self.limit)
        up = up.clamp(min=-self.limit, max=self.limit)
        glu = gate * torch.sigmoid(gate * self.alpha)
        out = torch.bmm(((up + 1) * glu), self.down_proj) + self.down_proj_bias[..., None, :]
        weights = routing_weights[token_idx, expert_ids].view(num_experts, per_expert, 1)
        weighted_output = (out * weights).view(routed, hidden)
        next_states = torch.zeros_like(hidden_states)
        next_states.index_add_(0, token_idx, weighted_output.to(hidden_states.dtype))
        return next_states.view(batch_size, -1, hidden)

    GptOssExperts._phantora_orig_forward = GptOssExperts.forward
    GptOssExperts.forward = _balanced_experts_forward
    GptOssExperts._phantora_balanced = experts


_STEP_LOG = None


def _log_step_cpu(step: int) -> None:
    """cluster-sim: record this process's CPU seconds at every step marker.

    The simulated clock ignores CPU time, but CPU tensor work really runs here (only the GPU is
    faked), so the CPU seconds between two markers show how much CPU work a step does (e.g. a CPU
    optimizer step). With PHANTORA_STEP_LOG_DIR set (analysis/run_phantora.py sets it), one JSON
    line per call goes to <dir>/cpu_<hostname>_<pid>.jsonl; without it nothing is recorded.
    """
    global _STEP_LOG
    d = os.environ.get("PHANTORA_STEP_LOG_DIR")
    if not d:
        return
    import json
    import socket
    if _STEP_LOG is None:
        _STEP_LOG = open(os.path.join(d, f"cpu_{_host_name()}_{os.getpid()}.jsonl"), "a", buffering=1)
    _STEP_LOG.write(json.dumps({
        "rank": int(os.environ.get("RANK", -1)), "local_rank": int(os.environ.get("LOCAL_RANK", -1)),
        "hostname": _host_name(), "pid": os.getpid(), "step": int(step),
        "process_time_s": _time.process_time(),
        "wall_s": _time_perf_counter_real(),
    }) + "\n")


def _time_perf_counter_real() -> float:
    # phantora_utils replaces time.perf_counter with the simulated clock; keep the real one here
    return _perf_counter() if os.environ.get("PHANTORA") is not None else _time.perf_counter()


def _host_name() -> str:
    """The simulated host: PHANTORA_HOSTNAME (several simulated hosts in one container) or the host name."""
    import socket
    return os.environ.get("PHANTORA_HOSTNAME") or socket.gethostname()


_SYNC_AT_EXIT = False


def _sync_at_exit_once() -> None:
    """At exit, wait until this process's GPU work, including the marker that closes the last step, has
    been simulated. Otherwise a rank can exit while its last markers are still queued in the simulator,
    which nothing drives once every rank has exited: the step they close then has no end (lite output) or
    a wrong one. Simulated times are unchanged; the process only waits."""
    global _SYNC_AT_EXIT
    if _SYNC_AT_EXIT:
        return
    _SYNC_AT_EXIT = True
    import atexit

    def sync():
        try:
            torch.cuda.synchronize()
        except Exception:  # noqa: BLE001 (exiting anyway)
            pass
    atexit.register(sync)


def mark_step(step: int) -> None:
    """Record a training-step boundary in the Phantora timeline.

    Puts a zero-duration `PhantoraMarker` event with tag `step` on the current CUDA
    stream; it lands in the timeline when the (simulated) stream reaches it, i.e.
    after the work queued before it. Call it at the start of each iteration, and once
    more after the loop (tag = number of iterations) to close the last step. A no-op
    outside Phantora.
    """
    if os.environ.get("PHANTORA") is None:
        return
    _log_step_cpu(step)
    _sync_at_exit_once()
    lib = ctypes.CDLL("libcuda.so.1")
    ptr = torch.cuda.current_stream().cuda_stream
    if ptr:
        device, sid = ctypes.cast(ptr, ctypes.POINTER(ctypes.c_int * 2)).contents
    else:  # the default stream: Phantora maps a null stream to (current device, 0)
        device, sid = torch.cuda.current_device(), 0
    lib.phantora_mark(ctypes.c_int(device), ctypes.c_int(sid), ctypes.c_int64(step))


def enable_function_tracer() -> None:
    if os.environ.get('PHANTORA') is not None:
        prefix = os.environ['PHANTORA_SOCKET_PREFIX']
        _enable_function_tracer(prefix + ".simulator.sock")

def disable_function_tracer() -> None:
    if os.environ.get('PHANTORA') is not None:
        _disable_function_tracer()

def enable_parameter_sharing() -> None:
    if os.environ.get('PHANTORA') is not None:
        torch.nn.parameter._enable_aggressive_sharing = True

def disable_parameter_sharing() -> None:
    if os.environ.get('PHANTORA') is not None:
        torch.nn.parameter._enable_aggressive_sharing = False


# Ops that CUDA autocast runs in its lower-precision dtype (AT_FORALL_LOWER_PRECISION_FP in
# aten/src/ATen/autocast_mode.h of PyTorch 2.9, plus the cudnn convolutions), by the __name__ of
# the Python callable that reaches __torch_function__ (torch.<op>, Tensor.<op>, F.<op>,
# torch.linalg.<op> as linalg_<op>, and the @ operator).
_AUTOCAST_LOWER_PRECISION_OPS = frozenset({
    "_convolution", "conv1d", "conv2d", "conv3d", "conv_tbc", "conv_transpose1d",
    "conv_transpose2d", "conv_transpose3d", "convolution", "cudnn_convolution",
    "cudnn_convolution_transpose", "prelu", "addmm", "addmv", "addr", "matmul", "__matmul__",
    "__rmatmul__", "einsum", "mm", "mv", "linalg_vecdot", "vecdot", "linear", "addbmm",
    "baddbmm", "bmm", "chain_matmul", "linalg_multi_dot", "multi_dot", "_thnn_fused_lstm_cell",
    "_thnn_fused_gru_cell", "lstm_cell", "gru_cell", "rnn_tanh_cell", "rnn_relu_cell",
    "_scaled_dot_product_flash_attention", "scaled_dot_product_attention",
})


class _PhantoraAutocastMode(torch.overrides.TorchFunctionMode):
    """Inside a CUDA autocast region, cast the inputs of autocast's lower-precision ops in Python.

    The Phantora tracer records an op when the dispatcher first sees it, before the Autocast
    dispatch key casts its inputs, so ``F.linear(x_fp32, w_fp32)`` under
    ``torch.autocast("cuda", dtype=torch.bfloat16)`` was timed as an fp32 linear while the GPU
    runs a bf16 one (MSH-355 F6). This mode does autocast's cast first, with the same rule as
    ``at::autocast::cached_cast``: every floating-point CUDA tensor argument that is not float64
    and not already the autocast dtype is cast with ``.to(dtype)``; fp32 leaves that require grad
    (weights) are cast once per autocast region while the autocast cache is enabled. The op then
    runs (and is recorded) with bf16/fp16 inputs and autocast finds nothing left to cast.

    Effect on the timeline: the op is timed at the autocast dtype, and the casts, which autocast
    ran inside the op where the tracer never saw them (charged nothing), are now charged as
    ``aten::to`` kernels. Ops autocast runs in fp32 (softmax, log, norms, losses, ...) are left
    alone: they are timed at the dtype of their inputs.
    """

    def __init__(self) -> None:
        super().__init__()
        self.cast_cache: dict[int, tuple["weakref.ReferenceType[torch.Tensor]", torch.Tensor]] = {}

    def _cast(self, t: object, dtype: torch.dtype) -> object:
        if not (isinstance(t, torch.Tensor) and t.is_cuda and t.is_floating_point()
                and t.dtype not in (torch.float64, dtype)):
            return t
        cacheable = (t.dtype == torch.float32 and t.requires_grad and t.is_leaf
                     and not t._is_view() and torch.is_autocast_cache_enabled())
        if not cacheable:
            return t.to(dtype)
        hit = self.cast_cache.get(id(t))
        if hit is not None and hit[0]() is t and hit[1].dtype == dtype:
            return hit[1]
        casted = t.to(dtype)
        self.cast_cache[id(t)] = (weakref.ref(t), casted)
        return casted

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if (getattr(func, "__name__", None) in _AUTOCAST_LOWER_PRECISION_OPS
                and torch.is_autocast_enabled("cuda")):
            from torch.utils._pytree import tree_map
            dtype = torch.get_autocast_dtype("cuda")
            args, kwargs = tree_map(lambda t: self._cast(t, dtype), (tuple(args), kwargs))
        return func(*args, **kwargs)


_AUTOCAST_MODE: _PhantoraAutocastMode | None = None
_AUTOCAST_DEPTH = 0


def install_phantora_autocast_patches() -> None:
    """Time ops under CUDA ``torch.autocast`` at the autocast dtype (MSH-355 F6).

    Runs at import of this module under Phantora. Wraps ``torch.amp.autocast_mode.autocast``
    (``torch.autocast`` and ``torch.cuda.amp.autocast``) ``__enter__``/``__exit__`` so that the
    outermost CUDA autocast region pushes a ``_PhantoraAutocastMode`` and its exit pops it (and
    drops the cast cache, as autocast drops its own). The mode acts only while
    ``torch.is_autocast_enabled("cuda")``, so ``autocast(enabled=False)`` inside a region is
    respected. Raises if the mode is not on top of the TorchFunctionMode stack at exit (another
    mode left un-popped), rather than popping someone else's mode.
    """
    if os.environ.get("PHANTORA") is None:
        return
    from torch.amp import autocast_mode
    cls = autocast_mode.autocast
    if getattr(cls, "_phantora_autocast_dtype", False):
        return
    _orig_enter = cls.__enter__
    _orig_exit = cls.__exit__

    def __enter__(self):
        global _AUTOCAST_MODE, _AUTOCAST_DEPTH
        ret = _orig_enter(self)
        if self.device == "cuda":
            if _AUTOCAST_DEPTH == 0:
                _AUTOCAST_MODE = _PhantoraAutocastMode()
                _AUTOCAST_MODE.__enter__()
            _AUTOCAST_DEPTH += 1
        return ret

    def __exit__(self, exc_type, exc_val, exc_tb):
        global _AUTOCAST_MODE, _AUTOCAST_DEPTH
        if self.device == "cuda":
            _AUTOCAST_DEPTH -= 1
            if _AUTOCAST_DEPTH == 0:
                stack = torch.overrides._get_current_function_mode_stack()
                if not stack or stack[-1] is not _AUTOCAST_MODE:
                    raise RuntimeError(
                        "phantora autocast patch: leaving the outermost CUDA autocast region, but its "
                        f"TorchFunctionMode is not on top of the mode stack ({stack}); a mode entered "
                        "inside the autocast region was not exited before it"
                    )
                _AUTOCAST_MODE.__exit__(None, None, None)
                _AUTOCAST_MODE = None
        return _orig_exit(self, exc_type, exc_val, exc_tb)

    cls.__enter__ = __enter__
    cls.__exit__ = __exit__
    cls._phantora_autocast_dtype = True


install_phantora_autocast_patches()

class RandomTokens(Dataset):
    def __init__(self, vocab_size, seq_len, size):
        self.len = size
        self.vocab_size = vocab_size
        self.seq_len = seq_len

    def __getitem__(self, index):
        data = torch.randint(0, self.vocab_size, (self.seq_len,))
        label = torch.randint(0, self.vocab_size, (self.seq_len,))
        return data, label

    def __len__(self):
        return self.len

class RandomImages(Dataset):
    def __init__(self, num_labels, shape, size):
        self.len = size
        self.num_labels = num_labels
        self.shape = shape
    
    def __getitem__(self, index):
        data = torch.randn(self.shape)
        label = torch.randint(0, self.num_labels, (1,))
        return data, label
    
    def __len__(self):
        return self.len

class RandomDiffusionImages(Dataset):
    def __init__(self, seq_len, shape, size):
        self.len = size
        self.seq_len = seq_len
        self.shape = shape
    
    def __getitem__(self, index):
        data = torch.randn(self.shape)
        embed = torch.randn((self.seq_len, 1024))
        return data, embed
    
    def __len__(self):
        return self.len
