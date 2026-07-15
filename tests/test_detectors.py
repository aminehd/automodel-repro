"""Unit tests for the detectors + config loader — no GPU, no network."""

from __future__ import annotations

from repro import loader, registry
from repro.result import RunResult, Status

registry.load_builtins()

CLEAN = "step 0 | epoch 0 | loss 4.20 | grad_norm 135.0\n" \
        "step 1 | epoch 0 | loss 2.10 | grad_norm 60.0"
NAN = "step 9 | loss 2.1 | grad_norm 900.0\nstep 10 | loss nan | grad_norm inf"
OOM = "step 0 | loss 3.0 | grad_norm 5.0\ntorch.cuda.OutOfMemoryError: CUDA out of memory"
STUCK = "\n".join(f"step {i} | loss 3.0 | grad_norm 5.0" for i in range(20))


def _run(out, rc=0):
    return RunResult.from_output("t", out, rc)


def test_nan_fires_on_parsed_field():
    f = registry.get_detector("nan").inspect(_run(NAN))
    assert f.fired and f.status is Status.NAN and f.at_step == 10


def test_nan_ignores_word_in_prose():
    # "nan" appears nowhere in step fields -> must stay clean
    f = registry.get_detector("nan").inspect(_run(CLEAN + "\nWARNING nanobind loaded"))
    assert not f.fired


def test_crash_on_nonzero_rc():
    f = registry.get_detector("crash").inspect(_run("Traceback (most recent call last):\nboom", rc=1))
    assert f.fired and f.status is Status.CRASH


def test_oom_beats_generic_crash():
    f = registry.get_detector("oom").inspect(_run(OOM, rc=1))
    assert f.fired and f.status is Status.OOM


def test_convergence_flags_flat_loss():
    f = registry.get_detector("convergence").inspect(_run(STUCK))
    assert f.fired and f.status is Status.REGRESSION


def test_convergence_clean_when_dropping():
    dropping = "\n".join(f"step {i} | loss {5.0 - i * 0.2:.2f} | grad_norm 5.0" for i in range(20))
    assert not registry.get_detector("convergence").inspect(_run(dropping)).fired


def test_parity_detects_divergence():
    det = registry.get_detector("parity")
    a = _run("step 0 | loss 2.00 | grad_norm 1")
    b = _run("step 0 | loss 2.05 | grad_norm 1")
    assert not det.compare(a, b).fired            # within tol
    c = _run("step 0 | loss 4.00 | grad_norm 1")
    assert det.compare(c, b).fired and det.compare(c, b).status is Status.MISMATCH


def test_loader_routes_keys_and_merges_defaults():
    toml = """
[defaults]
config = "x.yaml"
attn = "sdpa"
local_batch_size = 2
target = "modal"
gpu = "A100-80GB:2"

[[case]]
name = "a"
nproc = 2

[[case]]
name = "b"
attn = "eager"
nproc = 1
gpu = "A100-80GB"
compare_to = "a"
detect = ["parity"]
"""
    suite = loader.loads(toml)
    a, b = suite.cases
    assert a.spec.attn == "sdpa" and a.target.nproc == 2
    assert b.spec.attn == "eager" and b.compare_to == "a" and b.detect == ("parity",)
    assert a.spec.dp(a.target) == 2


def test_loader_rejects_unknown_keys():
    import pytest
    with pytest.raises(ValueError):
        loader.loads('[[case]]\nname="x"\nconfig="y"\nbogus=1\n')
