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


"""Real Dynamo registration and HTTP serving with CPU Mocker workers."""

import dataclasses
import json

import pytest
from kubernetes import client

from e2e import dynamo, gateway, kube, wait

# Native Mocker discovery uses one name for the model source and served alias.
# Matching the deployment's namespace/name to this public Phi-4 tokenizer keeps
# both contracts intact without patching the frontend or downloading weights.
NAMESPACE = "microsoft"
DEPLOYMENT = "phi-4"
MODEL = f"{NAMESPACE}/{DEPLOYMENT}"
PLANNER_IMAGE = "nvcr.io/nvidia/ai-dynamo/dynamo-planner-nightly:20261209-8d8c6cf"


@dataclasses.dataclass(frozen=True)
class Case:
    """The process behind the Dynamo runtime, and its serving topology."""

    backend: str
    mode: str


CASES = [
    Case(backend="vllm", mode="Unified"),
    Case(backend="sglang", mode="Unified"),
    Case(backend="mocker", mode="Unified"),
    Case(backend="vllm", mode="PrefillDecode"),
    Case(backend="sglang", mode="PrefillDecode"),
    Case(backend="mocker", mode="PrefillDecode"),
]


def deployment(case: Case) -> dict:
    """A complete deployment using the real fake-device allocation path."""
    engines = []
    phases = ("Prefill", "Decode") if case.mode == "PrefillDecode" else (None,)
    for phase in phases:
        if case.backend == "mocker":
            image = PLANNER_IMAGE
            command = ["python3", "-m", "dynamo.mocker"]
            args = [
                "--model-path",
                MODEL,
                "--model-name",
                "$(MODELPLANE_SERVED_MODEL_NAME)",
                "--speedup-ratio",
                "1000",
                "--num-gpu-blocks-override",
                "4096",
                "--kv-bytes-per-token",
                "16384",
            ]
        else:
            image = dynamo.MOCKER_IMAGE
            command = [f"dynamo-{case.backend}-mocker-server"]
            args = [
                "--listen",
                "0.0.0.0:30001",
                "--model",
                "$(MODELPLANE_SERVED_MODEL_NAME)",
                "--extra-engine-args",
                '{"engine":{"speedup_ratio":1000,"block_size":16}}',
            ]
        if phase:
            args.extend(["--disaggregation-mode", phase.lower()])
        engine = {
            "name": phase.lower() if phase else "main",
            "copies": 1,
            "members": [
                {
                    "role": "Standalone",
                    "nodeSelector": {
                        "devices": [
                            {
                                "name": "gpu",
                                "count": 1,
                                "selectors": [{"cel": 'device.driver == "gpu.example.com"'}],
                            }
                        ]
                    },
                    "template": {
                        "spec": {
                            "containers": [
                                {
                                    "name": "engine",
                                    "image": image,
                                    "command": command,
                                    "args": args,
                                    "env": [{"name": "DYN_COMPUTE_THREADS", "value": "1"}],
                                    "resources": {"requests": {"cpu": "100m", "memory": "128Mi"}},
                                }
                            ]
                        }
                    },
                }
            ],
        }
        if phase:
            engine["phase"] = phase
        engines.append(engine)
    return {
        "apiVersion": "modelplane.ai/v1alpha1",
        "kind": "ModelDeployment",
        "metadata": {"name": DEPLOYMENT, "namespace": NAMESPACE},
        "spec": {
            "replicas": 1,
            "template": {
                "spec": {
                    "serving": {"router": "Dynamo", "mode": case.mode},
                    "engines": engines,
                }
            },
        },
    }


def graphs(workload: kube.Cluster) -> list[dict]:
    """Graphs belonging to this deployment, across its generated namespaces."""
    objects = workload.custom.list_cluster_custom_object(
        "nvidia.com", "v1beta1", "dynamographdeployments", _request_timeout=kube.TIMEOUT_SECONDS
    )
    return [
        g
        for g in objects["items"]
        if any(
            c.get("podTemplate", {}).get("metadata", {}).get("labels", {}).get("modelplane.ai/deployment") == DEPLOYMENT
            for c in g["spec"]["components"]
        )
    ]


def ready(control_plane: kube.Cluster, workload: kube.Cluster, case: Case) -> dict:
    """Require the real operator's observed-generation readiness, then the service route."""
    found = graphs(workload)
    assert len(found) == 1, f"expected one graph, found {len(found)}"
    graph = found[0]
    status = graph.get("status", {})
    assert status.get("observedGeneration") == graph["metadata"]["generation"], "operator has not observed the graph"
    assert any(c["type"] == "Ready" and c["status"] == "True" for c in status.get("conditions", [])), status
    assert graph["spec"].get("backendFramework") == (None if case.backend == "mocker" else case.backend)
    engines = [c for c in graph["spec"]["components"] if c["type"] != "frontend"]
    assert len(engines) == (2 if case.mode == "PrefillDecode" else 1)
    for engine in engines:
        runtimes = [c for c in engine["podTemplate"]["spec"].get("initContainers", []) if c["name"] == "runtime"]
        assert len(runtimes) == (0 if case.backend == "mocker" else 1)
        if runtimes:
            assert runtimes[0]["command"] == [f"dynamo-{case.backend}-sidecar"]
            assert runtimes[0]["args"][:2] == ["--grpc-endpoint", "127.0.0.1:30001"]
    md = control_plane.modelplane("modeldeployments", DEPLOYMENT, NAMESPACE)
    assert md is not None
    assert any(
        c["type"] == "ReplicasReady" and c["status"] == "True" for c in md.get("status", {}).get("conditions", [])
    ), md.get("status")
    service = control_plane.modelplane("modelservices", "mock", NAMESPACE)
    assert service is not None
    assert any(
        c["type"] == "RoutingReady" and c["status"] == "True" for c in service.get("status", {}).get("conditions", [])
    ), service.get("status")
    return service


def exercise_serving(
    control_plane: kube.Cluster,
    workload: kube.Cluster,
    control_plane_client: gateway.Client,
    case: Case,
    url: str,
    body: dict,
) -> None:
    """Exercise completion streams and retain serving after an unsupported edit."""

    def completion() -> gateway.Response:
        response = control_plane_client.request(url, gateway.BEARER, body)
        assert response.status == 200, response
        return response

    response = wait.until(completion, timeout=120, what="the completion route to serve", retry=kube.RETRY)
    result = response.json()
    assert result["object"] == "chat.completion", result
    assert result["choices"][0]["finish_reason"] == "length", result
    assert result["usage"]["completion_tokens"] == 8, result

    stream = control_plane_client.request(url, gateway.BEARER, {**body, "stream": True})
    assert stream.status == 200, stream
    assert stream.content_type.startswith("text/event-stream"), stream
    frames = [line.removeprefix("data: ") for line in stream.body.splitlines() if line.startswith("data: ")]
    assert len(frames) > 1, stream
    assert frames[-1] == "[DONE]", stream
    chunks = [json.loads(frame) for frame in frames[:-1]]
    assert any(c.get("choices", [{}])[0].get("finish_reason") == "length" for c in chunks if c.get("choices")), chunks

    if case.backend == "vllm" and case.mode == "Unified":
        # Admission accepts an opaque image; reconciliation must retain the accepted graph.
        accepted = graphs(workload)[0]["metadata"]
        edited = deployment(case)
        container = edited["spec"]["template"]["spec"]["engines"][0]["members"][0]["template"]["spec"]["containers"][0]
        container["image"] = "example/unknown-engine:1"
        container["command"] = ["unknown-engine"]
        control_plane.custom.patch_namespaced_custom_object(
            "modelplane.ai",
            "v1alpha1",
            NAMESPACE,
            "modeldeployments",
            DEPLOYMENT,
            {"spec": edited["spec"]},
            _request_timeout=kube.TIMEOUT_SECONDS,
        )

        def retained() -> None:
            observed = control_plane.modelplane("modeldeployments", DEPLOYMENT, NAMESPACE)
            assert observed is not None
            assert any(
                c["type"] == "ReplicasScheduled" and c["status"] == "False" and c["reason"] == "InvalidTemplate"
                for c in observed.get("status", {}).get("conditions", [])
            ), observed.get("status")
            retained_graphs = graphs(workload)
            assert len(retained_graphs) == 1
            assert retained_graphs[0]["metadata"]["uid"] == accepted["uid"]
            assert retained_graphs[0]["metadata"]["generation"] == accepted["generation"]
            completion()

        wait.until(retained, timeout=120, what="an invalid edit to retain the serving graph", retry=kube.RETRY)


@pytest.mark.parametrize("case", CASES, ids=lambda c: f"{c.backend}-{c.mode}")
def test_serving(
    case: Case, control_plane: kube.Cluster, workload: kube.Cluster, control_plane_client: gateway.Client
) -> None:
    """A ModelDeployment serves streaming and non-streaming requests through its generated DGD."""
    try:
        control_plane.core.create_namespace(
            client.V1Namespace(metadata=client.V1ObjectMeta(name=NAMESPACE)), _request_timeout=kube.TIMEOUT_SECONDS
        )
    except client.ApiException as error:
        if error.status != 409:
            raise
    service = {
        "apiVersion": "modelplane.ai/v1alpha1",
        "kind": "ModelService",
        "metadata": {"name": "mock", "namespace": NAMESPACE},
        "spec": {
            "endpoints": [
                {
                    "name": "mock",
                    "selector": {
                        "matchLabels": {
                            "modelplane.ai/deployment": DEPLOYMENT,
                        }
                    },
                }
            ]
        },
    }
    control_plane.custom.create_namespaced_custom_object(
        "modelplane.ai", "v1alpha1", NAMESPACE, "modelservices", service, _request_timeout=kube.TIMEOUT_SECONDS
    )
    try:
        control_plane.custom.create_namespaced_custom_object(
            "modelplane.ai",
            "v1alpha1",
            NAMESPACE,
            "modeldeployments",
            deployment(case),
            _request_timeout=kube.TIMEOUT_SECONDS,
        )
        routed = wait.until(
            lambda: ready(control_plane, workload, case),
            timeout=25 * 60,
            what=f"{case.backend}/{case.mode} graph and ModelService to serve",
            retry=kube.RETRY,
        )
        ig = control_plane.modelplane("inferencegateways", "local", None)
        assert ig is not None
        url = ig["status"]["endpoints"]["openAI"] + "/chat/completions"
        body = {
            "model": routed["status"]["model"],
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 8,
            "ignore_eos": True,
        }

        exercise_serving(control_plane, workload, control_plane_client, case, url, body)

        # Verify that real running engine pods, rather than KWOK, claimed the fake devices.
        graph = graphs(workload)[0]
        namespace = graph["metadata"]["namespace"]
        claims = workload.custom.list_namespaced_custom_object(
            "resource.k8s.io", "v1", namespace, "resourceclaims", _request_timeout=kube.TIMEOUT_SECONDS
        )["items"]
        assert len(claims) == (2 if case.mode == "PrefillDecode" else 1), claims
        assert all(c.get("status", {}).get("allocation") for c in claims), claims
    finally:
        for plural, name in (("modelservices", "mock"), ("modeldeployments", DEPLOYMENT)):
            try:
                control_plane.custom.delete_namespaced_custom_object(
                    "modelplane.ai",
                    "v1alpha1",
                    NAMESPACE,
                    plural,
                    name,
                    body={"propagationPolicy": "Foreground"},
                    _request_timeout=kube.TIMEOUT_SECONDS,
                )
            except client.ApiException as error:
                if error.status != 404:
                    raise

        def removed() -> None:
            assert control_plane.modelplane("modeldeployments", DEPLOYMENT, NAMESPACE) is None
            assert control_plane.modelplane("modelservices", "mock", NAMESPACE) is None
            assert not graphs(workload)
            pods = workload.core.list_pod_for_all_namespaces(
                label_selector=f"modelplane.ai/deployment={DEPLOYMENT}", _request_timeout=kube.TIMEOUT_SECONDS
            )
            assert not pods.items, "the graph left running or terminating pods"

        wait.until(removed, timeout=10 * 60, what="the deployment and graph to be deleted", retry=kube.RETRY)
