# CPython PGO and LTO for QC DeepSeek V4.1

The PGO image adds a CPython 3.12.13 shared library to an existing QC image.
The build uses CPython's default profile training workload and enables LTO.
Use the same CPU architecture as the QC image and a build host with a
compatible glibc. The 910B3 measurement used AArch64 GCC 10.3.1 and glibc
2.34 for the build and ran on a base image with glibc 2.35.

From the repository root, build with the official CPython source archive and
the local QC image tag or a pinned registry image digest.

```bash
curl -fLO https://www.python.org/ftp/python/3.12.13/Python-3.12.13.tgz
PGO_BUILD_JOBS=8 bash tools/qc_dsv41/build_pgo_libpython.sh \
    Python-3.12.13.tgz /tmp/qc-dsv41-pgo
docker build --build-arg BASE_IMAGE=vllm-ascend-qc-dsv41:p16 \
    -f tools/qc_dsv41/Dockerfile.pgo -t vllm-ascend-qc-dsv41:p16-pgo \
    /tmp/qc-dsv41-pgo
```

Select the PGO image for the PGO-only run. The MoE range mask has its own
`--additional-config '{"enable_moe_range_mask":true}'` switch.

## Current QC image with vLLM 0.36.0

Build the root Dockerfile from this checkout. It pins vLLM 0.36.0 and applies
patches 01, 02, 05 and 06. The upstream renderer now preserves token IDs and
the incremental decoder selects a short prompt tail. Patch 06 keeps grounding
markers in assistant tool arguments consistent with the 1214 encoder.

Run both checks inside the image with a trusted 1214 model mounted at `/model`.

```bash
python3 tools/qc_dsv41/check_control_spans.py /model
python3 tools/qc_dsv41/check_prompt_cpu.py /model
```

The P19 and P20 recipes below use vLLM 0.34.0. Use the original P20 checkout
(`d97b2fc68`) for the P20 overlay. Patches 03 and 04 belong to these older images.

## P19 offline build and 1214 prompt checks

P19 applies a vLLM core patch to the local AArch64 P18 image. It keeps
the V4.1 chat template controls separate from literal message text through
tokenization, including multimodal tool results. Use tokenizer mode
`deepseek_v41`. Do not flatten the prompt and encode it again. Raw completion
strings, custom templates and tool namespaces are outside the patch scope.
The span logic follows the [1214 reference encoder](https://modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1214/file/view/master/encoding/encoding.py).

Run from the repository root at the P19 commit. The offline bundle must only
change files under tools/qc_dsv41 relative to P18. Use a trusted local copy
of the 1214 release with its encoding directory for the comparison.

```bash
ctx=$(mktemp -d)
git bundle create "$ctx/source.bundle" HEAD ^2574cf320b13c4467084dc14d8e2f60ea8e0ac64
docker build --network none --pull=false --build-arg REVISION="$(git rev-parse HEAD)" \
    -f tools/qc_dsv41/Dockerfile.p19 -t vllm-ascend-qc-dsv41:p19 "$ctx"
# Inside the P19 runtime with the model mounted read-only at /model
python3 /vllm-workspace/vllm-ascend/tools/qc_dsv41/check_control_spans.py /model
```

## Long prompts on the P20 runtime

The optional P20 image applies the CPU patch to vLLM core and overlays the
eight Ascend modules used in the A2 TP8 tests. Build from this checkout with
the pinned local P20 image available. The plugin wheel alone does not change
vLLM core.

```bash
docker build --network none --pull=false -f tools/qc_dsv41/Dockerfile.p20-cpu \
    -t vllm-ascend-qc-dsv41:p20-cpu .
# In the resulting container with the 1214 model mounted at /model
python3 /tmp/check_prompt_cpu.py /model
```

Use tokenizer mode `deepseek_v41`. Its byte-level decoder primes the stream
with the last 32 prompt tokens when at least four ordinary tokens remain in
that window and the decoded tail ends cleanly. Other decoders, incomplete
UTF-8 endings and special-token-heavy tails keep the full prompt. Native signed int arrays use NumPy bounds checks. The prefix cache
key format stays unchanged. Static snapshots remain opt-in.
