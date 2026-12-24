# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import atexit
import hashlib
import json
import os
import shutil
import signal
import tempfile
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path

import torch
import torch_npu
from vllm import envs
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.parallel_state import get_node_count, get_world_group
from vllm.logger import logger

from vllm_ascend.ascend_config import AscendCompilationConfig

# TODO: Temporary workaround. Remove this static kernel blacklist once these ops are supported.
STATIC_KERNEL_BLACKLIST = (
    "TopKV2",  # minimax-m3 910C
    "GenericBlockSparseAttention",  # minimax-m3 910C
    "QuantBatchMatmulV3",  # glm5.2 910C
    "TransposeQuantBatchMatMul",  # dsv4 950
    "QuantLightningIndexer",  # glm5.2 950
    "PoolKeyIndexer",  # glm5.3-flash
)


def initialize_static_kernel_runtime(vllm_config: VllmConfig, *, capture: bool = False) -> None:
    if capture:
        parallel = vllm_config.parallel_config
        if parallel.pipeline_parallel_size > 1:
            raise RuntimeError("Static kernel compilation during graph warmup requires PP=1")
        spec = vllm_config.speculative_config
        if spec is not None and not spec.enforce_eager:
            draft_parallel = spec.draft_parallel_config
            if draft_parallel is not None and draft_parallel.tensor_parallel_size != parallel.tensor_parallel_size:
                raise RuntimeError("Static kernel compilation requires target and draft to use the same TP ranks")

        handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
        try:
            import npugraph_ex
            from npugraph_ex._acl_concrete_graph import static_kernel
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)
        atexit.unregister(npugraph_ex._finalize)
        if not static_kernel._use_process_isolation:
            raise RuntimeError("Capture-time static kernels require isolated installation support")

    if "LOCAL_WORLD_SIZE" not in os.environ:
        parallel_config = vllm_config.parallel_config
        local_world_size = parallel_config.local_world_size * parallel_config.data_parallel_size_local
        if parallel_config.data_parallel_external_lb:
            world_size = torch.distributed.get_world_size()
            if world_size != parallel_config.world_size_across_dp:
                raise RuntimeError("Static kernels require the complete DP worker world")
            local_world_size, remainder = divmod(world_size, get_node_count())
            if remainder:
                raise RuntimeError("Static kernels require equal worker counts on each node")
        os.environ["LOCAL_WORLD_SIZE"] = str(local_world_size)

    from npugraph_ex._acl_concrete_graph.static_kernel import _set_static_kernel_blacklist

    _set_static_kernel_blacklist(list(STATIC_KERNEL_BLACKLIST))


def prepare_static_kernels(forward_fn: Callable[[CUDAGraphMode], None], config: AscendCompilationConfig) -> None:
    from npugraph_ex._acl_concrete_graph.static_kernel import compile_static_kernel

    options = {
        "force_eager": True,
        "static_kernel_compile": True,
        "super_kernel_optimize": config.enable_super_kernel,
        "disable_static_kernel_compile_cache": envs.VLLM_DISABLE_COMPILE_CACHE,
    }
    forward_started = False

    def collect() -> None:
        nonlocal forward_started
        forward_started = True
        forward_fn(CUDAGraphMode.NONE)
        # TorchNPU 2.13 collects operators inside a temporary graph.
        if not torch.npu.is_current_stream_capturing():
            torch.npu.synchronize()

    compile_static_kernel(collect, config=options)
    if not forward_started:
        logger.warning("Static kernel compilation skipped operator collection. Running ordinary graph warmup.")
        forward_fn(CUDAGraphMode.NONE)


def release_static_kernels() -> None:
    """Release installed kernels after all participating workers have released their graphs."""
    from npugraph_ex._acl_concrete_graph.static_kernel import uninstall_static_kernel

    uninstall_static_kernel()


def _snapshot_digest(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted((root / "static_kernel").rglob("*")):
        if path.is_file():
            digest.update(str(path.relative_to(root)).encode())
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def capture_with_snapshot(
    vllm_config: VllmConfig, config: AscendCompilationConfig, num_blocks: int, capture: Callable[[], int]
) -> int:
    """Select one trusted installation for all local ranks, or populate it after normal capture."""
    from npugraph_ex._acl_concrete_graph import static_kernel
    from vllm.config.utils import hash_config

    if not config.static_kernel_snapshot_dir or envs.VLLM_DISABLE_COMPILE_CACHE or get_node_count() != 1:
        return capture()
    world = get_world_group()
    key = (
        hash_config(vllm_config),
        vllm_config.model_config.model,
        vllm_config.model_config.max_model_len,
        num_blocks,
        vllm_config.compilation_config.cudagraph_capture_sizes,
        version("vllm-ascend"),
        torch.__version__,
        torch_npu.__version__,
        torch_npu.npu.utils.get_cann_version(),
        torch_npu.npu.get_device_name(),
        torch.are_deterministic_algorithms_enabled(),
        torch_npu.npu._get_deterministic_level(),
        STATIC_KERNEL_BLACKLIST,
    )
    root = Path(config.static_kernel_snapshot_dir)
    target = root / hashlib.sha256(json.dumps(key).encode()).hexdigest()
    marker = target / "digest"
    try:
        valid = (target / "static_kernel/ai_core/config.ini").is_file() and marker.read_text() == _snapshot_digest(
            target
        )
    except OSError:
        valid = False
    # All workers must agree before entering TorchNPU's collective compiler.
    votes: list[object] = [None] * world.world_size
    torch.distributed.all_gather_object(votes, (str(target), valid), group=world.cpu_group)
    if all(vote == (str(target), True) for vote in votes):
        torch_npu.npu._aclnn_reselect_static_kernel_with_path(str(target))
        logger.info("Selected static kernel snapshot %s", target)
        config.enable_static_kernel = False
        try:
            return capture()
        finally:
            config.enable_static_kernel = True

    logger.info("Static kernel snapshot miss for %s", target)
    result = capture()
    install = getattr(static_kernel, "_current_install_path", None)
    if (
        world.rank == 0
        and install
        and not target.exists()
        and (Path(install) / "static_kernel/ai_core/config.ini").is_file()
    ):
        try:
            root.mkdir(mode=0o700, parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=root) as temp:
                stage = Path(temp) / "snapshot"
                shutil.copytree(install, stage)
                (stage / "digest").write_text(_snapshot_digest(stage))
                stage.rename(target)
                logger.info("Saved static kernel snapshot %s", target)
        except OSError as exc:
            logger.warning("Cannot save static kernel snapshot: %s", exc)
    return result
