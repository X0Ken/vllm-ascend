# Optional A3 shared-expert fusion for DeepSeek V4.1 Flash

Use this preset for a **colocated** TP4/DP4/EP16 deployment with W4A8 routed
experts and replicated W8A8 shared experts. It requires a CANN MegaMoE build
with mixed INT4/INT8 support. Keep the original configuration for other layouts.
From the repository root, supply the following argument to vLLM.

```sh
--additional-config "$(cat examples/deepseek_v41/a3_megamoe_shared.json)"
```

Check the worker logs for the INT8 shared-expert fusion gate and for any
subsequent fallback. The operator and weight handling from upstream
[#22128](https://github.com/vllm-project/vllm-ascend/pull/22128) and
[#23642](https://github.com/vllm-project/vllm-ascend/pull/23642) are already
present in this revision.

On one 16-die A3 node with DSpark K5, 102400 input tokens, a 97280-token
HBM prefix hit and 1024 generated tokens per request, median output tokens
per second over five waves after two warmups were as follows.

| Configuration | C8 | C16 | C32 |
|---|---:|---:|---:|
| Fused MC2 mode 1, sharded shared weights | 1161 | 1862 | 2725 |
| MegaMoE mode 2, replicated shared weights | 1094 | 1811 | 2659 |
| MegaMoE mode 3, replicated shared weights | 1150 | 1884 | 2778 |

Changing mode 2 to 3 improved the geometric mean by 4.54%. Relative to mode
1 with sharded weights the gain was 0.71%, with a 0.95% loss at C8. This
preset leaves serving defaults unchanged.
