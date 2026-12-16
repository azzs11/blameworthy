import torch
from hypothesis import given
from hypothesis import strategies as st

from blameworthy.train import PROTOCOL, train, without


@given(n=st.integers(1, 200), data=st.data())
def test_without_drops_exactly_one_and_keeps_order(n, data):
    i = data.draw(st.integers(0, n - 1))
    k = without(n, i)
    assert len(k) == n - 1
    assert i not in k.tolist()
    assert torch.all(k[1:] > k[:-1])


def _toy(n=96, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 1, 28, 28, generator=g)
    y = torch.randint(0, 10, (n,), generator=g)
    return x, y


def test_training_is_bit_deterministic():
    x, y = _toy()
    a = train("mnist_lr", x, y, seed=3, epochs=2)
    b = train("mnist_lr", x, y, seed=3, epochs=2)
    for p, q in zip(a.parameters(), b.parameters(), strict=True):
        assert torch.equal(p, q)


def test_matches_dattri_reference_loop():
    """Tensor batching == dattri's train_mnist_lr fed by an unshuffled DataLoader."""
    from dattri.benchmark.datasets.mnist import train_mnist_lr
    from torch.utils.data import DataLoader, TensorDataset

    x, y = _toy()
    bs = PROTOCOL["mnist_lr"][0]
    ref = train_mnist_lr(DataLoader(TensorDataset(x, y), batch_size=bs), seed=7, epoch_num=3)
    ours = train("mnist_lr", x, y, seed=7, epochs=3)
    for p, q in zip(ref.parameters(), ours.parameters(), strict=True):
        assert torch.allclose(p, q, atol=1e-6)


def test_mlp_matches_dattri_reference_loop_including_dropout_rng():
    """The MLP has dropout, so the DataLoader's per-epoch RNG draw must be mirrored."""
    from dattri.benchmark.datasets.mnist import train_mnist_mlp
    from torch.utils.data import DataLoader, TensorDataset

    x, y = _toy(n=150)
    bs = PROTOCOL["mnist_mlp"][0]
    ref = train_mnist_mlp(DataLoader(TensorDataset(x, y), batch_size=bs), seed=5, epoch_num=2)
    ours = train("mnist_mlp", x, y, seed=5, epochs=2)
    for p, q in zip(ref.parameters(), ours.parameters(), strict=True):
        assert torch.equal(p, q)
