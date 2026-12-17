"""Single-chain Potts and FK sampling for `peapods potts`."""

import tomllib
from pathlib import Path

import numpy as np

from peapods import Potts, RandomCluster
from peapods.potts import _atomic_output

_COUPLING = {"p", "beta", "critical"}
_MODEL = _COUPLING | {"model", "shape", "q", "boundary", "algorithm", "seed", "resume"}
_SAMPLING = {"n_sweeps", "warmup_sweeps", "measure_interval", "points", "annulus"}
_OUTPUT = {"output", "checkpoint"}


def add_potts_args(parser):
    parser.add_argument("--config", help="TOML file (CLI options take precedence)")
    parser.add_argument(
        "--model", choices=("potts", "fk"), help="Chain type (default: potts)"
    )
    parser.add_argument("--resume", help="Load a checkpoint instead of initializing")
    init = parser.add_argument_group("new chain")
    init.add_argument("--shape", type=int, nargs=2, metavar=("ROWS", "COLS"))
    init.add_argument(
        "--q", type=float, help="Integer colors (potts) or real weight (fk)"
    )
    coupling = init.add_mutually_exclusive_group()
    coupling.add_argument("--p", type=float, help="Bond probability")
    coupling.add_argument(
        "--beta", type=float, help="Equal-color coupling (potts only)"
    )
    coupling.add_argument(
        "--critical",
        action="store_true",
        default=None,
        help="Square-lattice p_c (q >= 1)",
    )
    init.add_argument("--boundary", choices=("periodic", "open"))
    init.add_argument(
        "--algorithm",
        choices=("sw", "wolff", "cm", "sweeny"),
        help="sw or wolff for potts, cm or sweeny for fk",
    )
    init.add_argument("--seed", type=int)
    sampling = parser.add_argument_group("sampling")
    sampling.add_argument("--n-sweeps", type=int, help="Steps after warmup")
    sampling.add_argument(
        "--warmup-sweeps", type=int, help="Steps to discard (default: 0)"
    )
    sampling.add_argument(
        "--measure-interval", type=int, help="Measure every N steps (default: 1)"
    )
    sampling.add_argument(
        "--point",
        dest="points",
        action="append",
        nargs=2,
        metavar=("ROW", "COL"),
        type=int,
        help="Mark a site for FK connectivity (repeat up to 9 times)",
    )
    sampling.add_argument(
        "--annulus",
        nargs=4,
        type=int,
        metavar=("ROW", "COL", "INNER", "OUTER"),
        help="Record one-arm events across a square annulus",
    )
    parser.add_argument(
        "-o", "--output", help="Save samples and run parameters to .npz"
    )
    parser.add_argument("--checkpoint", help="Save the final chain for --resume")


def _options(args):
    config = {}
    if args.config is not None:
        with open(args.config, "rb") as f:
            config = tomllib.load(f)
        if unknown := config.keys() - {"model", "sampling", "output"}:
            raise ValueError(f"unknown TOML sections: {', '.join(sorted(unknown))}")

    def section(name, fields):
        values = config.get(name, {})
        if not isinstance(values, dict):
            raise ValueError(f"expected a [{name}] table")
        if unknown := values.keys() - fields:
            raise ValueError(f"unknown [{name}] options: {', '.join(sorted(unknown))}")
        overrides = {
            k: v for k, v in vars(args).items() if k in fields and v is not None
        }
        if overrides.keys() & _COUPLING:
            for key in _COUPLING:
                values.pop(key, None)
        return values | overrides

    return (
        section("model", _MODEL),
        section("sampling", _SAMPLING),
        section("output", _OUTPUT),
    )


def _chain(kind, resume, params):
    if kind not in ("potts", "fk"):
        raise ValueError("model must be 'potts' or 'fk'")
    cls = Potts if kind == "potts" else RandomCluster
    if resume is not None:
        if params:
            raise ValueError("--resume cannot be combined with new chain parameters")
        return cls.load(resume)
    if "shape" not in params or "q" not in params:
        raise ValueError("new chains require --shape and --q")
    if kind == "fk" and "beta" in params:
        raise ValueError("--beta is only available for the potts model")
    return cls(**params)


def _output_path(output, checkpoint, resume, config):
    for key, value in (
        ("output", output),
        ("checkpoint", checkpoint),
        ("resume", resume),
    ):
        if value is not None and (not isinstance(value, str) or not value):
            raise ValueError(f"{key} must be a nonempty path")
    if config and checkpoint and Path(config).resolve() == Path(checkpoint).resolve():
        raise ValueError("--checkpoint cannot overwrite --config")
    if output is None:
        return None
    if not output.endswith(".npz"):
        output += ".npz"
    dest = Path(output)
    for name in (resume, checkpoint, config):
        if name is None:
            continue
        other = Path(name)
        if dest.resolve() == other.resolve() or (
            dest.exists() and other.exists() and dest.samefile(other)
        ):
            raise ValueError("--output must be separate from the checkpoint and config")
    return output


def _summary(kind, model, start, samples):
    rows, cols = model.shape
    count = len(samples["n_open"])
    print(
        f"{kind} {rows}x{cols} {model.boundary} q={model.q} p={model.p} "
        f"algorithm={model.algorithm} seed={model.seed} steps={start}->{model.steps} "
        f"samples={count}"
    )
    if not count:
        return
    means = [
        f"{key}={samples[key].mean():.6g}"
        for key in (
            "bond_density",
            "n_clusters",
            "largest_fraction",
            "energy",
            "magnetization",
            "arm",
        )
        if key in samples
    ]
    if "partition" in samples:
        connected = np.all(samples["partition"] == 0, axis=1)
        means.append(f"all_connected={connected.mean():.6g}")
    event = "winding" if model.boundary == "periodic" else "crossing"
    row, col = samples["span"].mean(axis=0)
    print("Means:", *means, f"{event}(row,col)=({row:.6g},{col:.6g})")


def run_potts_cli(args):
    params, sampling, files = _options(args)
    kind = params.pop("model", "potts")
    resume = params.pop("resume", None)
    if "n_sweeps" not in sampling:
        raise ValueError("--n-sweeps is required")
    sampling.setdefault("warmup_sweeps", 0)
    sampling.setdefault("measure_interval", 1)
    checkpoint = files.get("checkpoint")
    output = _output_path(files.get("output"), checkpoint, resume, args.config)

    model = _chain(kind, resume, params)
    start = model.steps
    options = sampling.copy()
    if "points" in options and (
        not isinstance(options["points"], list) or not options["points"]
    ):
        raise ValueError("points must be a nonempty list of [row, column] pairs")
    if "annulus" in options:
        if not isinstance(options["annulus"], list) or len(options["annulus"]) != 4:
            raise ValueError("annulus must contain [row, column, inner, outer]")
        row, col, inner, outer = options["annulus"]
        options["annulus"] = ((row, col), inner, outer)
    samples = model.sample(**options)
    _summary(kind, model, start, samples)
    if output is not None:
        with _atomic_output(output) as archive:
            np.savez(
                archive,
                **samples,
                **sampling,
                model=kind,
                shape=model.shape,
                q=model.q,
                p=model.p,
                boundary=model.boundary,
                algorithm=model.algorithm,
                seed=np.uint64(model.seed),
                start_steps=start,
                steps=model.steps,
            )
        print(f"Results saved to {output}")
    if checkpoint is not None:
        model.save(checkpoint)
        print(f"Checkpoint saved to {checkpoint}")
