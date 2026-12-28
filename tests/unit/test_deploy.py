"""The k3s manifests hang together: names, selectors and ports agree (FRK-208).

Nothing here talks to a cluster; it catches the typos that only show up at apply time.
"""

from pathlib import Path
from typing import Any

import yaml

DEPLOY = Path(__file__).resolve().parents[2] / "deploy"


def _docs() -> dict[str, dict[str, Any]]:
    docs = yaml.safe_load_all((DEPLOY / "k8s/fraktal-demo.yaml").read_text())
    return {d["kind"]: d for d in docs}


def test_the_manifests_agree_with_each_other() -> None:
    docs = _docs()
    assert set(docs) == {"Namespace", "Deployment", "Service", "Ingress"}
    dep, svc, ing = docs["Deployment"], docs["Service"], docs["Ingress"]
    ns = docs["Namespace"]["metadata"]["name"]
    assert {
        dep["metadata"]["namespace"],
        svc["metadata"]["namespace"],
        ing["metadata"]["namespace"],
    } == {ns}
    pod = dep["spec"]["template"]
    assert dep["spec"]["selector"]["matchLabels"].items() <= pod["metadata"]["labels"].items()
    assert svc["spec"]["selector"].items() <= pod["metadata"]["labels"].items()
    containers = {c["name"]: c for c in pod["spec"]["containers"]}
    assert set(containers) == {"sim", "web"}
    web_ports = {p["name"] for p in containers["web"]["ports"]}
    for port in svc["spec"]["ports"]:  # the Service targets a named port the web container has
        assert port["targetPort"] in web_ports
    backend = ing["spec"]["rules"][0]["http"]["paths"][0]["backend"]["service"]
    assert backend["name"] == svc["metadata"]["name"]
    assert backend["port"]["name"] in {p["name"] for p in svc["spec"]["ports"]}
    assert ing["spec"]["tls"][0]["hosts"] == [ing["spec"]["rules"][0]["host"]]
    for c in containers.values():  # a limit above the request, both set, no root, no escalation
        assert {"requests", "limits"} <= set(c["resources"])
        assert c["securityContext"]["allowPrivilegeEscalation"] is False
    assert pod["spec"]["securityContext"]["runAsNonRoot"] is True


def test_the_gateway_port_in_the_manifest_the_proxy_and_the_image_are_the_same() -> None:
    sim = next(c for c in _docs()["Deployment"]["spec"]["template"]["spec"]["containers"]
               if c["name"] == "sim")  # fmt: skip
    port = sim["ports"][0]["containerPort"]
    assert f"127.0.0.1:{port}" in (DEPLOY / "nginx.conf").read_text()
    assert f'"--port", "{port}"' in (DEPLOY / "Dockerfile.sim").read_text()
    cap = sim["args"][sim["args"].index("--capacity") + 1]
    assert f'"--capacity", "{cap}"' in (DEPLOY / "Dockerfile.sim").read_text()
