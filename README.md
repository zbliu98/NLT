# Spatio-temporal Multivariate Time Series Forecast with Chosen Variables

Code for **Variable-Parameter Iterative Pruning (VIP)**, from the TMLR paper
[Spatio-temporal Multivariate Time Series Forecast with Chosen Variables](https://openreview.net/forum?id=MZKuJKEgGR)
by Zibo Liu, Zhe Jiang, Zelin Xu, Tingsong Xiao, Yupu Zhang, Zhengkun Xiao, Haibo Wang, and Shigang Chen.

VIP learns a fixed set of sensor locations and a set of attention dimensions under
a sensing budget. From the selected locations' histories, it forecasts future
values at every location. It combines iterative pruning, dynamic extrapolation,
and prioritized replay during training.

## Setup

Use Python 3.10 or newer in a virtual environment. Install a suitable PyTorch
build for your CUDA version first if needed, then install the project dependencies.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Training uses a visible CUDA GPU when available and falls back to CPU. Set
`--device cpu` or `--device cuda:0` to choose explicitly.

## Data

The paper uses the traffic and air-quality datasets described in the
[GinAR repository](https://github.com/GestaltCogTeam/GinAR).
The [prepared dataset archive](https://pan.baidu.com/s/13FNCcxHFFNKdhgFF2ptYww)
uses passcode `1234`. Unpack the prepared files under the repository's `data/`
directory. Use `--data-dir` to choose another location.

| Dataset | Required files within `data/` | Nodes | Train / validation / test |
| --- | --- | ---: | --- |
| METR-LA | `METRLA/data.npz`, `METRLA/METRLA.csv` | 207 | 70% / 15% / 15% |
| PEMS-BAY | `PEMSBAY/data.npz`, `PEMSBAY/PEMSBAY.csv` | 325 | 70% / 15% / 15% |
| PEMS04 | `PEMS04/data.npz`, `PEMS04/PEMS04.csv` | 307 | 60% / 20% / 20% |
| PEMS08 | `PEMS08/data.npz`, `PEMS08/PEMS08.csv` | 170 | 60% / 20% / 20% |
| AQI | `AQI/AQI.npy` | 350 | 60% / 20% / 20% |

Traffic archives contain a `data` array shaped `[time, node, channel]` with
the observation, time of day, and day of week channels expected by the supplied
configuration. The CSV files contain graph edges. The AQI array is shaped
`[time, node]` and the model uses its learned extrapolation bridge without
a supplied graph. In graph-free training, a straight-through scale lets the forecasting
loss update selected-variable scores without changing the bridge used at inference.
All datasets use 12 input steps and 12 forecast steps. The
time step is five minutes for traffic and one hour for AQI. Normalization
statistics are computed from the training split only.

## Train and evaluate

From the repository root:

```bash
# VIP with pretraining of the full-sensing base forecaster
python -m model.train --dataset PEMS08 --pretrain --seed 0

# VIP from scratch
python -m model.train --dataset PEMS08 --seed 0

# Train for a specified sensing budget
python -m model.train --dataset METRLA --pretrain --sensor-budget 21
```

The default deployment ratio is 10%, rounded up to a whole location. The
training loop stops at the exact budget and freezes the selected locations
and attention dimensions. It uses validation MAE during training and reports
MAE, RMSE, and MAPE on the test set only for the final model. Use
`--validation-only` in validation sweeps.

The dataset-specific model configuration is in [model/STSF.yaml](model/STSF.yaml).
`--rb`, `--rp`, `--buffer-size`, `--alpha`, `--lr`, `--batch-size`,
`--gamma1`, `--gamma2`, `--gamma3`, `--rand-num`, and `--param-rand-num`
expose the hyperparameters in Table 2. Run `python -m model.train --help` for
the complete options. The `slurm_*.sh` files are convenience launchers and
also run in a regular Bash shell.

Table 3 reports means over four independent runs. For a new four-run evaluation,
choose four distinct seeds and average the metrics from the four corresponding
JSON files. For example:

```bash
for seed in 0 1 2 3; do
  python -m model.train --dataset PEMS08 --pretrain --seed "$seed"
done
```

The commands reproduce the evaluation protocol. The original run logs, exact
seed list, baseline implementations, and paper result tables are not bundled
with this repository. Use the paper for the reported scores.

## Forecast from the selected locations

Each run saves model weights and a `*-selection.json` next to them in
`saved_models/` (or the directory set with `--save-dir`). The JSON includes
the ordered node indices, the retained dimensions for each attention layer,
the training scaler, and the validation and optional test metrics.

For example, with a CPU deployment and `windows` shaped
`[batch, input_steps, selected_nodes, features]` in the saved node order:

```python
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from lib.data_prepare import load_graph
from model.stsf import STSF

weights = Path("saved_models/<your-run>.pt")
meta = json.loads(weights.with_name(f"{weights.stem}-selection.json").read_text())
dataset = meta["dataset"]
graph = None if dataset == "AQI" else load_graph(
    str(Path("data") / dataset / f"{dataset}.csv"), meta["model_args"]["num_nodes"]
)
model = STSF(SimpleNamespace(adj=graph), **meta["model_args"])
model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
model.eval()

mean, std = meta["scaler"]["mean"], meta["scaler"]["std"]
x = torch.as_tensor(windows, dtype=torch.float32, device="cpu").clone()
x[..., 0] = (x[..., 0] - mean) / std
forecast = model.predict_observed(
    x, torch.tensor(meta["selected_nodes"]), torch.tensor(meta["parameter_indices"])
)
forecast = forecast * std + mean  # [batch, forecast_steps, all_nodes, 1]
```

The legacy checkpoint originally distributed here predates the fixed-mask
export and has no matching selection file. Train with this release to produce
a deployable checkpoint and its matching masks.

## Smoke tests

With `pytest` installed, run `python -m pytest -q` from the repository root.
The tests use synthetic data and do not require the benchmark datasets or a GPU.

## Citation

```bibtex
@article{liu2026stcv,
  title   = {Spatio-temporal Multivariate Time Series Forecast with Chosen Variables},
  author  = {Liu, Zibo and Jiang, Zhe and Xu, Zelin and Xiao, Tingsong and
             Zhang, Yupu and Xiao, Zhengkun and Wang, Haibo and Chen, Shigang},
  journal = {Transactions on Machine Learning Research},
  year    = {2026},
  url     = {https://openreview.net/forum?id=MZKuJKEgGR}
}
```

This work was supported in part by the National Science Foundation under Grant CNS-2312676.
