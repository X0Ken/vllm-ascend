# Engram lookback

## Description

Gather the tokens preceding the device-side computed count in reverse order.
For one resident request with five draft tokens, `prepare_decode_row` also writes
the six verification inputs and their positions in the same launch.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| states | Input | Computed count, history, sampled token and draft tokens | int32 or int64 | Contiguous device rows |
| batch | Output | Six IDs, six positions, one sequence length and six padding flags | int32, int64, bool | Contiguous vectors |
| starts | Output | Query boundaries including optional trailing padding | int32 | 2 or 3 elements |
| lookback | Output | Three previous token IDs or -1 before the start | int32 | 1 × 3 |

## Constraints

With 25 cache groups, at most 256 blocks per group and a 2048-slot row, `prepare_decode_pages` also publishes the masked block tables and raw slots. Each program reads the current UVA count and original page row independently. Disabled groups and trailing slots receive -1.

The fused path requires one unpadded decode row at request index zero and five
contiguous draft IDs. The caller owns all buffers. The kernel reads the count
on device so graph replay follows draft acceptance.

## Origin and Differences

The single-row path combines vLLM sampled-token assembly with the Ascend Engram
lookback gather. The general batch path retains the separate gather.

## Test Cases

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_engram_lookback.py
```
