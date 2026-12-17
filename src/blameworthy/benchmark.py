"""Load the dattri MNIST benchmark artifacts as plain tensors.

dattri's MNIST settings use the first 5,000 training images and the first 500
test images, in dataset order. Everything here keeps that order so row i of
any truth table means training example i.
"""

from __future__ import annotations

import os
import zipfile
from dataclasses import dataclass
from pathlib import Path

import torch

HF_ROOT = "https://huggingface.co/datasets/trais-lab/dattri-benchmark/resolve/main"
N_TRAIN = 5000
N_TEST = 500
SETTINGS = ("mnist_lr", "mnist_mlp")

# MNIST normalisation used by dattri (torchvision ToTensor + Normalize).
_MEAN, _STD = 0.1307, 0.3081


def data_root() -> Path:
    """Where downloaded artifacts and results live.

    $BLAMEWORTHY_DATA if set; else data/ in a source checkout (gitignored);
    else ~/.cache/blameworthy for an installed package.
    """
    if env := os.environ.get("BLAMEWORTHY_DATA"):
        return Path(env).expanduser()
    repo = Path(__file__).resolve().parents[2]
    if (repo / "pyproject.toml").exists():
        return repo / "data"
    return Path.home() / ".cache" / "blameworthy"


@dataclass(frozen=True)
class MnistSlice:
    x_train: torch.Tensor  # (5000, 1, 28, 28) float32, normalised
    y_train: torch.Tensor  # (5000,) int64
    x_test: torch.Tensor  # (500, 1, 28, 28)
    y_test: torch.Tensor  # (500,)


def load_mnist(root: Path | None = None, n_test: int = N_TEST) -> MnistSlice:
    from torchvision import datasets

    root = (root or data_root()) / "mnist"
    tr = datasets.MNIST(root, train=True, download=True)
    te = datasets.MNIST(root, train=False, download=True)

    def prep(ds, n):
        x = ds.data[:n].float().div(255.0).sub(_MEAN).div(_STD).unsqueeze(1)
        y = ds.targets[:n].clone().long()
        return x.contiguous(), y

    x_tr, y_tr = prep(tr, N_TRAIN)
    x_te, y_te = prep(te, n_test)
    return MnistSlice(x_tr, y_tr, x_te, y_te)


@dataclass(frozen=True)
class GroundTruth:
    loo_targets: torch.Tensor  # (5000, 500): test loss of the model trained without train i
    loo_removed: torch.Tensor  # (5000,): removed index per row
    lds_targets: torch.Tensor  # (50, 500): test loss of models trained on half-subsets
    lds_subsets: torch.Tensor  # (50, 2500): train indices of each subset
    full_models: list[Path]  # 50 full-data checkpoints (different seeds, shuffled)
    half_models: list[Path]


def _fetch(url: str, dest: Path) -> None:
    import urllib.request

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)  # noqa: S310 - fixed https host
    tmp.rename(dest)


@dataclass(frozen=True)
class Targets:
    loo_targets: torch.Tensor  # (5000, 500)
    lds_targets: torch.Tensor  # (50, 500), negated loss
    lds_subsets: torch.Tensor  # (50, 2500)


def load_targets(setting: str, root: Path | None = None) -> Targets:
    """Only the truth tables (~10 MB), not the checkpoints: enough to grade scores."""
    if setting not in SETTINGS:
        raise ValueError(f"unknown setting {setting!r}; expected one of {SETTINGS}")
    base = (root or data_root()) / "dattri" / setting
    files = ("loo/target_values_loo.pt", "lds/target_values_lds.pt", "lds/indices_lds.pt")
    for f in files:
        if not (base / f).exists():
            _fetch(f"{HF_ROOT}/{setting}/{f}?download=true", base / f)
    loo, lds, sub = (torch.load(base / f, map_location="cpu") for f in files)
    return Targets(loo, lds, sub.long())


def download_setting(setting: str, root: Path | None = None) -> Path:
    if setting not in SETTINGS:
        raise ValueError(f"unknown setting {setting!r}; expected one of {SETTINGS}")
    base = (root or data_root()) / "dattri" / setting
    files = [
        "lds/indices_lds.pt",
        "lds/target_values_lds.pt",
        "loo/indices_loo.pt",
        "loo/target_values_loo.pt",
        f"{setting}_full.zip",
        f"{setting}_half.zip",
    ]
    for f in files:
        if not (base / f).exists():
            _fetch(f"{HF_ROOT}/{setting}/{f}?download=true", base / f)
    for kind in ("full", "half"):
        if not (base / kind).exists():
            with zipfile.ZipFile(base / f"{setting}_{kind}.zip") as z:
                z.extractall(base / kind)
    return base


def load_ground_truth(setting: str, root: Path | None = None) -> GroundTruth:
    base = download_setting(setting, root)

    def ckpts(kind: str) -> list[Path]:
        dirs = sorted((p for p in (base / kind).iterdir() if p.is_dir()), key=lambda p: int(p.name))
        return [d / "model_weights_0.pt" for d in dirs]

    def ld(p: str) -> torch.Tensor:
        return torch.load(base / p, map_location="cpu")

    return GroundTruth(
        loo_targets=ld("loo/target_values_loo.pt"),
        loo_removed=ld("loo/indices_loo.pt").long(),
        lds_targets=ld("lds/target_values_lds.pt"),
        lds_subsets=ld("lds/indices_lds.pt").long(),
        full_models=ckpts("full"),
        half_models=ckpts("half"),
    )
