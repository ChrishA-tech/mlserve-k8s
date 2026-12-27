import glob

import kubernetes_validate
import yaml


def test_manifests_valid_against_k8s_schema():
    n = 0
    for f in glob.glob("k8s/*.yaml"):
        for d in yaml.safe_load_all(open(f)):
            kubernetes_validate.validate(d, "1.29", strict=True)
            n += 1
    assert n == 6


def test_security_context_hardened():
    dep = [
        d for f in glob.glob("k8s/*.yaml") for d in yaml.safe_load_all(open(f)) if d["kind"] == "Deployment"
    ][0]
    c = dep["spec"]["template"]["spec"]["containers"][0]["securityContext"]
    assert (
        c["readOnlyRootFilesystem"]
        and not c["allowPrivilegeEscalation"]
        and c["capabilities"]["drop"] == ["ALL"]
    )
    assert dep["spec"]["template"]["spec"]["securityContext"]["runAsNonRoot"]
