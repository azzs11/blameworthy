# blameworthy

Training-data attribution asks which training examples are responsible for a prediction.
The honest answer — retrain without each example and look — costs thousands of trainings,
so the field usually grades its methods against a proxy.

This repo works in the small regime where the honest answer is already computed
(the [dattri](https://github.com/TRAIS-Lab/dattri) exact leave-one-out benchmarks for MNIST)
and checks attribution against it instead. Laptop-scale, CPU, $0.

Status: early. Nothing here is a result yet.

## Setup

```bash
uv sync
uv run pytest
```

## Credit

Built on influence functions (Koh & Liang, 2017), TracIn (Pruthi et al., 2020),
TRAK (Park et al., 2023), datamodels / LDS (Ilyas et al., 2022), and dattri
(Deng et al., 2024) and its released ground truth. None of those are mine.
