# automodel-repro

**Reproduce an upstream training bug from a config file, not a one-off script.**

Chasing a NaN loss, an OOM, a tensor-parallel crash, or a convergence regression
in a big training repo means running the same recipe a dozen ways — single-GPU,
multi-GPU, this attention impl vs that one, on hardware you have to rent. This
turns that loop into declarative config: each `[[case]]` is one run, submitted to
a target (local `torchrun` or a **Modal** GPU) and scored by pluggable
**detectors**. A new bug is a new `.toml`. A new *kind* of check is one small
class.

Built while working [NVIDIA-NeMo/Automodel #2208](https://github.com/NVIDIA-NeMo/Automodel/issues/2208)
("Gemma4 NaN with SDPA") — see the [case study](examples/nemo-2208-casestudy.md).

```bash
pip install -e .            # + `pip install modal` for the modal target
repro list configs/gemma4_sdpa_nan.toml
repro run  configs/gemma4_sdpa_nan.toml --only gemma4_2b_sdpa_dp4
```

```
▶ gemma4_2b_sdpa_dp4  [modal:A100-80GB:4]  attn=sdpa lbs=2 tp=1 nproc=4
   ✓
▶ gemma4_2b_eager_dp2  [modal:A100-80GB:2]  attn=eager lbs=2 tp=1 nproc=2
   ✓                              # parity vs the sdpa run: final loss matches

==== SUMMARY ====
  gemma4_2b_sdpa_dp4                 ✓
  gemma4_2b_eager_dp2                ✓
```

## Why config-driven

A reproduction is **data first, code second**. The knobs that make a bug appear
or vanish — attention impl, batch size, tensor- vs data-parallel degree,
activation checkpointing, the exact recipe flags — are exactly what you sweep. So
they live in a config, and the code stays fixed:

```toml
[defaults]
config = "examples/vlm_finetune/gemma4/gemma4_2b.yaml"
attn = "sdpa"
local_batch_size = 2          # the issue's stated trigger
target = "modal"
gpu = "A100-80GB:2"
detect = ["nan", "crash", "oom"]
expect = "clean"              # the hypothesis; the bench flags any disagreement

[[case]]
name = "gemma4_2b_sdpa_dp4"
nproc = 4
gpu = "A100-80GB:4"

[[case]]                       # differential: eager should converge like sdpa
name = "gemma4_2b_eager_dp2"
attn = "eager"
nproc = 2
detect = ["nan", "crash", "parity"]
compare_to = "gemma4_2b_sdpa_dp2"
```

`expect` turns every run into an assertion: state what you think happens, and the
bench surfaces the cases that disagree — that's where the bug (or the fix) is.

## What it catches

Detectors are chosen per case; each returns a typed `Finding`. Built in:

| detector | fires on | issue family |
|---|---|---|
| `nan` | non-finite loss / grad_norm (parsed fields, not a string match) | #2208, #1883, #2207, #737 |
| `crash` | non-zero exit + the child's real traceback tail | #2243, #2681, #1687 |
| `oom` | CUDA out-of-memory (called out separately from crash) | #1176, #1853, #1093 |
| `convergence` | loss that won't trend down over the run | #1408, #1509 |
| `parity` | a run's final loss diverging from a `compare_to` baseline | #2118, #1863 |

## Where it runs

Same command, same detectors, different hardware — so results compare cleanly:

- **`local`** — `torchrun`/`python` against a checkout (`./external/<repo>` or
  `$REPRO_REPOS/<repo>`). For single-GPU cases you can fit.
- **`modal`** — a [Modal](https://modal.com) GPU of any type/count
  (`gpu = "A100-80GB:4"`, `"H100"`, ...). The image (repo, ref, torch, pip) is
  declared once in `[image]`; point `ref` at a fork branch to test a fix.

## Extending it — one file

A *completely new* check is a subclass + a decorator, dropped in `plugins/`
(auto-loaded) or any module passed with `--plugin`:

```python
from repro.detectors.base import Detector
from repro.registry import detector
from repro.result import Finding, RunResult, Status

@detector("grad_spike")
class GradSpikeDetector(Detector):
    def inspect(self, run: RunResult) -> Finding:
        for s in run.steps:
            if s.grad_norm not in ("nan", "inf") and float(s.grad_norm) > 1e4:
                return Finding("grad_spike", True, Status.REGRESSION, at_step=s.i,
                               detail=f"grad_norm {s.grad_norm} at step {s.i}")
        return Finding.clear("grad_spike")
```

Now `detect = ["grad_spike"]` works in any config. New submission backend? Same
story: subclass `Runner`, `@runner("slurm")`. The registry wires everything by
name — no core edits, no if/else ladders.

## Architecture

```
src/repro/
  spec.py        Spec · Target · Case · Suite · ImageEnv   (frozen, typed)
  result.py      RunResult · Step · Finding · Report · Status(enum)
  registry.py    @runner / @detector decorators + plugin loading
  command.py     Spec+Target -> argv  (python for 1 GPU, torchrun for N)
  loader.py      TOML -> Suite  (routes keys to Spec/Target/Case)
  engine.py      launch -> detect -> report  (baselines cached for `compare_to`)
  cli.py         run · list · detectors · runners
  runners/       base.py · local.py · modal.py · _modal_app.py
  detectors/     base.py · nan · crash · oom · convergence · parity
  plugins/       drop-in detectors/runners (auto-registered)
configs/         one TOML per issue
tests/           detector + loader unit tests (no GPU, no network)
```

- **Typed core.** Frozen dataclasses + `Enum` statuses; runners and detectors are
  ABCs. The data (`Spec`) never knows how to launch or judge — those are resolved
  by name through the registry.
- **Two detector shapes.** `Detector` judges one run; `ComparativeDetector` judges
  a run against a `compare_to` baseline (parity, regression). The differential
  case so many of these bugs need is first-class.
- **No hidden coupling.** Detectors never import each other; adding one can't
  break another. `tests/` runs the whole judgement path with zero GPU.

## Install

```bash
git clone https://github.com/aminehd/automodel-repro
cd automodel-repro
pip install -e .        # needs setuptools/hatchling; `pip install modal` for modal target
pytest                  # detector + loader tests, no GPU needed
```

## License

MIT
