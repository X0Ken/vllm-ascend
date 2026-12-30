# Single-request decode metadata

## Description

After graph capture, the V4.1 worker builds native plans for each supported
sequence length and compiles the kernel. The V4.1 model state binds replay buffers during the first eligible metadata
capture. Subsequent verification steps call `prepare_decode_pages` with the
bound layout. A grid of 54 programs reads the accepted position and live page
counts independently. No program consumes a value written by a peer.

## Parameters

| Parameter | Direction | Shape and type | Purpose |
| --- | --- | --- | --- |
| Computed count and history | Input | One device row of token IDs and an int32 count | Select current positions and three lookback tokens |
| Page sources and counts | Input | 25 int64 addresses and 25 int32 counts | Read current cache allocations |
| Replay descriptor | Input | 118 int64 words | Locate 24 slot views, five plan tables and two rotary groups |
| Page destinations and slots | Output | 25 page rows and 25 × 2048 int32 slots | Publish active pages and pad unused slots |
| Compression state | Output | Two rings of five integers, six masks and six source positions each | Publish complete pairs and their rotary rows |
| Plan destinations | Output | Five vectors of 1024 int32 words | Restore native attention and indexer plans |

## Constraints

The kernel requires one unpadded six-token verification row, 8192 maximum
tokens and the 25-group cache layout with 32-token pages in groups 1 and 2
and 128-token pages elsewhere. The worker retains all pointed-to tensors,
including about 160 MiB of native plan tables per rank. Other layouts use the
existing metadata builders. Counts are read from the current UVA buffer on
each launch.

## Origin and Differences

Adapted from [the 910 runner](https://github.com/chiro2001/dsv41-910-latency/tree/c5d9d80a5d160e7ec4d0c06124ad5917c34aa3b1/runner).
The model passes a layout through the attention metadata interface and reuses
the existing input and page kernels as device functions.

## Test Cases

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_engram_lookback.py
```
