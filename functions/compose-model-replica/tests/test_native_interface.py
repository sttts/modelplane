# Copyright 2026 The Modelplane Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Native protocol detection is shared by placement and graph lowering."""

import dataclasses
import json
from pathlib import Path

import pytest
from function import native_interface


@pytest.mark.parametrize(
    "path", sorted((Path(__file__).parent / "testdata" / "native-interface").glob("*.json")), ids=lambda p: p.stem
)
def test_inspect(path: Path) -> None:
    """Infer the runtime contract without mutating native launches or confusing setup flags."""
    case = json.loads(path.read_text())
    interface = native_interface.inspect(case["container"])
    got = {
        "interface": dataclasses.asdict(interface),
        "runtime_args": native_interface.runtime_args(interface, case["phase"]),
        "system_port": native_interface.system_port({"containers": [case["container"]]}, interface),
    }
    assert got == case["want"], case["reason"]


@dataclasses.dataclass
class NeedsRuntimeCase:
    """Whether every pod using a Worker template owns serving ranks."""

    name: str
    reason: str
    member: dict
    want: bool


def _worker(*, image: str, command: list[str], args: list[str], nodes: int) -> dict:
    """A native Worker whose replicated pods share one launch template."""
    return {
        "role": "Worker",
        "worker": {"nodes": nodes},
        "template": {"spec": {"containers": [{"name": "engine", "image": image, "command": command, "args": args}]}},
    }


NEEDS_RUNTIME_CASES = [
    NeedsRuntimeCase(
        name="VLLMHybridLocalRank",
        reason="A hybrid-DP Worker with one local rank still needs its own registration.",
        member=_worker(
            image="vllm/vllm-openai:v0.32.0",
            command=["vllm", "serve"],
            args=[
                "Qwen/Qwen3-0.6B",
                "--data-parallel-hybrid-lb",
                "--data-parallel-size",
                "2",
                "--data-parallel-size-local",
                "1",
                "--nnodes",
                "2",
                "--grpc-port=30001",
            ],
            nodes=1,
        ),
        want=True,
    ),
    NeedsRuntimeCase(
        name="HybridLocalRanks",
        reason="One runtime registers both local ranks on each hybrid-DP node.",
        member=_worker(
            image="vllm/vllm-openai:v0.32.0",
            command=["vllm", "serve"],
            args=[
                "Qwen/Qwen3-0.6B",
                "--data-parallel-hybrid-lb",
                "--data-parallel-size=4",
                "--data-parallel-size-local=2",
                "--nnodes=2",
                "--grpc-port=30001",
            ],
            nodes=1,
        ),
        want=True,
    ),
    NeedsRuntimeCase(
        name="VLLMHeadlessSharedFlags",
        reason="A headless follower never receives a serving runtime, even with shared DP and gRPC flags.",
        member=_worker(
            image="vllm/vllm-openai:v0.32.0",
            command=["vllm", "serve"],
            args=[
                "Qwen/Qwen3-0.6B",
                "--headless",
                "--data-parallel-hybrid-lb",
                "--data-parallel-size=4",
                "--data-parallel-size-local=2",
                "--nnodes=2",
                "--grpc-port=30001",
            ],
            nodes=1,
        ),
        want=False,
    ),
    NeedsRuntimeCase(
        name="VLLMSharedGRPC",
        reason="A TP Worker sharing the leader's gRPC flags remains compute-only.",
        member=_worker(
            image="vllm/vllm-openai:v0.32.0",
            command=["vllm", "serve"],
            args=["Qwen/Qwen3-0.6B", "--tensor-parallel-size=2", "--nnodes=2", "--grpc-port=30001"],
            nodes=1,
        ),
        want=False,
    ),
    NeedsRuntimeCase(
        name="VLLMUnitDPSize",
        reason="An explicit default DP size of one does not turn a TP Worker into a serving node.",
        member=_worker(
            image="vllm/vllm-openai:v0.32.0",
            command=["vllm", "serve"],
            args=["Qwen/Qwen3-0.6B", "--data-parallel-size=1", "--nnodes=2", "--grpc-port=30001"],
            nodes=1,
        ),
        want=False,
    ),
    NeedsRuntimeCase(
        name="AttentionLocalRank",
        reason="Each attention-DP node registers its own local serving rank.",
        member=_worker(
            image="lmsysorg/sglang:latest",
            command=["python3", "-m", "sglang.launch_server"],
            args=[
                "--model-path",
                "Qwen/Qwen3-0.6B",
                "--tp-size",
                "2",
                "--attn-dp-size",
                "2",
                "--nnodes",
                "2",
                "--grpc-port=30001",
            ],
            nodes=1,
        ),
        want=True,
    ),
    NeedsRuntimeCase(
        name="AttentionLocalRanks",
        reason="A runtime can register multiple attention-DP ranks local to the same node.",
        member=_worker(
            image="lmsysorg/sglang:latest",
            command=["python3", "-m", "sglang.launch_server"],
            args=[
                "--model-path",
                "Qwen/Qwen3-0.6B",
                "--tp-size=4",
                "--attn-dp-size=4",
                "--nnodes=2",
                "--grpc-port=30001",
            ],
            nodes=1,
        ),
        want=True,
    ),
    NeedsRuntimeCase(
        name="SGLangSharedGRPC",
        reason="Shared gRPC arguments do not add a runtime to an ordinary TP follower.",
        member=_worker(
            image="lmsysorg/sglang:latest",
            command=["python3", "-m", "sglang.launch_server"],
            args=["--model-path", "Qwen/Qwen3-0.6B", "--tp-size=4", "--nnodes=2", "--grpc-port=30001"],
            nodes=1,
        ),
        want=False,
    ),
    NeedsRuntimeCase(
        name="AttentionSizeOne",
        reason="An explicit attention-DP size of one preserves compute-only TP behavior.",
        member=_worker(
            image="lmsysorg/sglang:latest",
            command=["python3", "-m", "sglang.launch_server"],
            args=[
                "--model-path",
                "Qwen/Qwen3-0.6B",
                "--tp-size=4",
                "--attn-dp-size=1",
                "--nnodes=2",
                "--grpc-port=30001",
            ],
            nodes=1,
        ),
        want=False,
    ),
]


@pytest.mark.parametrize("case", NEEDS_RUNTIME_CASES, ids=lambda case: case.name)
def test_needs_runtime(case: NeedsRuntimeCase) -> None:
    """Only serving Workers get a node-local runtime; shared TP flags are insufficient."""
    got = native_interface.needs_runtime(case.member)
    assert got == case.want, case.reason
