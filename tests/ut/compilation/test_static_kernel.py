# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from vllm_ascend.compilation import static_kernel as sk


class TestStaticKernelSnapshot(unittest.TestCase):
    def test_install_reuse_and_fallback(self):
        with TemporaryDirectory() as temp:
            install = Path(temp) / "install"
            ini = install / "static_kernel/ai_core/config.ini"
            ini.parent.mkdir(parents=True)
            ini.write_text("load_priority=test")
            graph = SimpleNamespace(static_kernel=SimpleNamespace(_current_install_path=install))
            config = SimpleNamespace(static_kernel_snapshot_dir=temp + "/cache", enable_static_kernel=True)
            model = SimpleNamespace(model="test", max_model_len=4096)
            vllm = SimpleNamespace(model_config=model, compilation_config=SimpleNamespace(cudagraph_capture_sizes=[6]))
            npu = MagicMock(__version__="test")
            npu.npu.utils.get_cann_version.return_value = "test"
            npu.npu.get_device_name.return_value = "A2"
            npu.npu._get_deterministic_level.return_value = 0
            remote_valid = True

            def gather(votes, vote, group):
                votes[:] = [vote, (vote[0], remote_valid)]

            def capture():
                return 42 if config.enable_static_kernel else 13

            with (
                patch.dict(sys.modules, {"npugraph_ex._acl_concrete_graph": graph}),
                patch.object(sk, "torch_npu", npu),
                patch.object(sk.envs, "VLLM_DISABLE_COMPILE_CACHE", False),
                patch.object(sk, "version", return_value="test"),
                patch.object(sk, "get_node_count", return_value=1),
                patch.object(sk, "get_world_group", return_value=SimpleNamespace(rank=0, world_size=2, cpu_group=None)),
                patch("vllm.config.utils.hash_config", return_value="model"),
                patch.object(sk.torch.distributed, "all_gather_object", side_effect=gather),
            ):
                self.assertEqual(sk.capture_with_snapshot(vllm, config, 4, capture), 42)
                self.assertEqual(sk.capture_with_snapshot(vllm, config, 4, capture), 13)
                self.assertTrue(config.enable_static_kernel)
                self.assertEqual(sk.capture_with_snapshot(vllm, config, 5, capture), 42)
                remote_valid = False
                self.assertEqual(sk.capture_with_snapshot(vllm, config, 4, capture), 42)
                remote_valid = True
                selected = npu.npu._aclnn_reselect_static_kernel_with_path
                (Path(selected.call_args.args[0]) / ini.relative_to(install)).write_text("corrupt")
                self.assertEqual(sk.capture_with_snapshot(vllm, config, 4, capture), 42)
                self.assertEqual(selected.call_count, 1)
