# mHC collapse

## Description

Compute the weighted sum of four residual streams in FP32 from left to right
and round once to BF16 at the end of the decoder.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| x | Input | Residuals | BF16 | T × 4 × 5120 |
| weights | Input | Per-token mixing coefficients | FP32 | T × 4 |
| result | Output | Collapsed rows | BF16 | T × 5120 |

## Constraints

The A2 caller dispatches five or six contiguous rows on one device. Graph
replay uses the same input shapes. There are no in-place writes.

## Origin and Differences

This replaces the eager multiply, reduction, and cast with five independent
1024-column tiles per token. Each tile loads all four inputs directly.

## Test Cases

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_mhc_collapse.py
```
