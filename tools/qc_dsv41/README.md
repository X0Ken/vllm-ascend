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
