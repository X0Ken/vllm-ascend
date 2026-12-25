# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Launch one A3 PD role on eight or sixteen devices."""

import argparse
import json
import os

DEFAULT_MODE = "ced"


def main():
    """Keep the tested P/D settings together; inherit credentials and network identity."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=["prefill", "decode"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--mode", choices=["ordinary", "ced"], default=DEFAULT_MODE)
    parser.add_argument("--decode-spec", type=int, choices=[0, 5], default=5)
    parser.add_argument("--served-model-name", default="dsv41")
    parser.add_argument("--port", type=int)
    parser.add_argument("--kv-port", type=int)
    parser.add_argument("--devices", help="Default: P uses 0-7, D uses 8-15 on one 16-chip A3 node")
    parser.add_argument("--dry-run", action="store_true", help="Print argv and explicit environment defaults")
    parser.add_argument("--tp", type=int, choices=(1, 2, 4, 8), default=8)
    parser.add_argument("--dp", type=int, choices=(1, 2, 4, 8, 16), default=1)
    parser.add_argument("--trace-replay", action="store_true")
    args = parser.parse_args()
    world = args.tp * args.dp
    if world not in (8, 16):
        parser.error("Expected 8 chips per role on a shared node or 16 per dedicated node")
    producer = args.role == "prefill"
    spec = 0 if producer else args.decode_spec
    additional = {
        "enable_cpu_binding": True,
        "ascend_compilation_config": {"enable_npugraph_ex": True, "enable_static_kernel": False},
        "enable_flashcomm1": False,
        "enable_fused_mc2": 1,
        "enable_dsv41_engram_wkv_tp": True,
        "dsv41_ced_role": "prefill" if producer and args.mode == "ced" else ("off" if producer else "decode"),
        "dsv41_ced_trace": args.trace_replay,
    }
    transfer = {
        "kv_connector": "MooncakeHybridConnector",
        "kv_role": "kv_producer" if producer else "kv_consumer",
        "kv_port": args.kv_port or (27000 if producer else 28000),
        "kv_load_failure_policy": "fail",
        "kv_connector_extra_config": {
            "named_cache_transfer": True,
            "prefill": {"tp_size": args.tp, "dp_size": args.dp},
            "decode": {"tp_size": args.tp, "dp_size": args.dp},
        },
    }
    capture = [6, 12, 18, 24, 30, 36, 42, 48, 72, 96, 144, 192] if spec else [1, 2, 4, 8, 16, 24, 32]
    command = [
        "vllm",
        "serve",
        args.model,
        "--served-model-name",
        args.served_model_name,
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port or (18990 if producer else 18991)),
        "--tensor-parallel-size",
        str(args.tp),
        "--data-parallel-size",
        str(args.dp),
        "--data-parallel-size-local",
        str(args.dp),
        "--enable-expert-parallel",
        "--distributed-executor-backend",
        "mp",
        "--safetensors-load-strategy",
        "lazy",
        "--quantization",
        "ascend",
        "--dtype",
        "bfloat16",
        "--block-size",
        "128",
        "--max-model-len",
        "150000",
        "--max-num-batched-tokens",
        "8192",
        "--max-num-seqs",
        "32",
        "--gpu-memory-utilization",
        "0.90",
        "--enable-prefix-caching",
        "--tokenizer-mode",
        "deepseek_v41",
        "--reasoning-parser",
        "deepseek_v41",
        "--tool-call-parser",
        "deepseek_v41",
        "--enable-auto-tool-choice",
        "--enable-prompt-tokens-details",
        "--enable-per-request-metrics",
        "--async-scheduling",
        "--no-disable-hybrid-kv-cache-manager",
        "--swa-bounded-replay",
        "--additional-config",
        json.dumps(additional),
        "--kv-transfer-config",
        json.dumps(transfer),
        "--engram-config",
        json.dumps({"cpu_offload": True, "dp_shared_memory": args.dp > 1}),
        "--compilation-config",
        json.dumps({"cudagraph_mode": "NONE" if producer else "FULL_DECODE_ONLY", "cudagraph_capture_sizes": capture}),
    ]
    if producer:
        command += ["--enforce-eager"]
    if spec:
        command += [
            "--speculative-config",
            json.dumps({"method": "dspark", "num_speculative_tokens": spec, "enforce_eager": False}),
        ]
    defaults = {
        "ASCEND_RT_VISIBLE_DEVICES": args.devices
        or ",".join(map(str, range(world) if producer or world == 16 else range(8, 16))),
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "HCCL_BUFFSIZE": "1024",
        "HCCL_DETERMINISTIC": "false",
        "HCCL_OP_EXPANSION_MODE": "AIV",
        "TASK_QUEUE_ENABLE": "1",
        "LOCAL_WORLD_SIZE": str(world),
        "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
        "PYTHONHASHSEED": "0",
        "OMP_NUM_THREADS": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "VLLM_ENGINE_READY_TIMEOUT_S": "36000",
    }
    if args.dry_run:
        print(json.dumps({"mode": args.mode, "argv": command, "environment_defaults": defaults}, indent=2))
        return
    if not os.environ.get("VLLM_HOST_IP"):
        parser.error("Set VLLM_HOST_IP to this node's transfer address before launching")
    if not os.environ.get("VLLM_API_KEY"):
        parser.error("Set VLLM_API_KEY from the shared proxy secret file before launching")
    if os.environ.get("VLLM_USE_V2_MODEL_RUNNER", "1") != "1":
        parser.error("This PD entrypoint requires the v2 model runner")
    env = dict(os.environ)
    for key, value in defaults.items():
        env.setdefault(key, value)
    env["ASCEND_RT_VISIBLE_DEVICES"] = defaults["ASCEND_RT_VISIBLE_DEVICES"]
    env.setdefault("HCCL_IF_IP", env["VLLM_HOST_IP"])
    os.execvpe(command[0], command, env)


if __name__ == "__main__":
    main()
