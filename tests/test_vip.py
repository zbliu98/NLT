import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from model.NLT_trainer import PrioritizedReplayBuffer
from model.pruning import pruning_schedule, select_active
from model.stsf import STSF
from model.train import main


def test_schedule_stops_at_budget_and_ties_use_node_ids():
    steps = list(pruning_schedule(10, 12, 3, 0.4, 0.2, 2))
    assert steps == [(6, 8), (3, 6)]
    active = torch.tensor([8, 4, 7, 0])
    assert select_active(torch.tensor([1., -2., 1., 1.]), active, 2).tolist() == [0, 4]
    assert list(pruning_schedule(10, 12, 10, 0.4, 0.2, 2)) == [(10, 12)]


def test_prioritized_replay_removes_only_samples_needed_for_room():
    rng = np.random.default_rng(2)
    buffer = PrioritizedReplayBuffer(2, 1.0, rng)
    sample = torch.tensor([[1.]])
    buffer.add(sample, sample, sample, sample, [0.0])
    buffer.add(sample + 1, sample, sample, sample, [1.0])
    assert buffer.make_room(0) == []
    selected, = buffer.make_room(1)
    assert selected[-1] == 0
    assert len(buffer.samples) == 1


@pytest.mark.parametrize("with_graph", [False, True])
def test_forecasting_uses_only_frozen_inputs_and_predicts_all_nodes(with_graph):
    args = SimpleNamespace(adj=torch.eye(6) if with_graph else None, rb=0.1, rp=0.05)
    model = STSF(
        args, num_nodes=6, in_steps=2, out_steps=2, input_dim=1, input_embedding_dim=4,
        tod_embedding_dim=0, dow_embedding_dim=0, adaptive_embedding_dim=4,
        num_heads=2, num_layers=1, dropout=0,
    )
    chosen = torch.tensor([1, 4, 5])
    params = torch.tensor([[0, 1, 4, 5], [2, 3, 6, 7]])
    x = torch.randn(2, 2, 6, 1)
    output = model(x, chosen, params, chosen, params)[0]
    output.square().mean().backward()
    assert model.data_mask.grad[chosen].abs().sum() > 0
    assert model.data_mask.grad[[0, 2, 3]].abs().sum() == 0
    assert output.shape == (2, 2, 6, 1)
    model.eval()
    with torch.no_grad():
        expected = model(x, chosen, params, chosen, params)[0]
    torch.testing.assert_close(model.predict_observed(x[:, :, chosen], chosen, params), expected)


@pytest.mark.parametrize("pretrain", [False, True])
def test_cli_saves_final_subset_and_only_reports_final_metrics(tmp_path, pretrain):
    data = tmp_path / "data" / "AQI"
    data.mkdir(parents=True)
    rng = np.random.default_rng(7)
    np.save(data / "AQI.npy", rng.uniform(1, 5, size=(45, 8)).astype(np.float32))
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "model" / "STSF.yaml").read_text())
    config = {"AQI": config["AQI"]}
    cfg = config["AQI"]
    cfg.update(num_nodes=8, in_steps=2, out_steps=2, batch_size=4, max_epochs=1)
    cfg["model_args"].update(
        num_nodes=8, in_steps=2, out_steps=2, input_embedding_dim=4,
        adaptive_embedding_dim=4, feed_forward_dim=8, num_layers=1, dropout=0,
    )
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    out = tmp_path / "runs"
    argv = [
        "--config", str(config_path), "--data-dir", str(data.parent), "--save-dir", str(out),
        "--dataset", "aqi", "--device", "cpu", "--sensor-budget", "3", "--rb", "0.4",
        "--rp", "0.4", "--buffer-size", "4", "--replay-samples", "2",
    ]
    if pretrain:
        argv.extend(["--pretrain", "--validation-only"])
    assert main(argv) == 0
    selection_file, = out.glob("VIP-*-selection.json")
    meta = json.loads(selection_file.read_text())
    weights = torch.load(
        out / selection_file.name.replace("-selection.json", ".pt"), weights_only=True
    )
    assert meta["sensor_budget"] == 3
    assert len(set(meta["selected_nodes"])) == 3
    assert all(len(head) == 2 for head in meta["parameter_indices"])
    assert meta["validation_mae"] >= 0
    assert ("test_metrics" in meta) is not pretrain
    assert ("FC1.weight" in weights) and ("FC2.weight" not in weights)


def test_traffic_cli_uses_graph_and_default_ten_percent_budget(tmp_path):
    dataset = "PEMS08"
    data = tmp_path / "data" / dataset
    data.mkdir(parents=True)
    rng = np.random.default_rng(13)
    series = rng.uniform(0.5, 5, size=(45, 11, 3)).astype(np.float32)
    series[..., 1] = (np.arange(45) % 12 / 12)[:, None]
    series[..., 2] = (np.arange(45) // 12 % 7)[:, None]
    np.savez(data / "data.npz", data=series)
    (data / f"{dataset}.csv").write_text(
        "from,to,distance\n" + "".join(f"{i},{i + 1},{i + 1}\n" for i in range(10))
    )
    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / "model" / "STSF.yaml").read_text())[dataset]
    cfg.update(num_nodes=11, in_steps=2, out_steps=2, batch_size=6)
    cfg["model_args"].update(
        num_nodes=11, in_steps=2, out_steps=2, steps_per_day=12,
        input_embedding_dim=3, tod_embedding_dim=2, dow_embedding_dim=2, adaptive_embedding_dim=3,
        feed_forward_dim=8, num_layers=1, dropout=0,
    )
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump({dataset: cfg}))
    out = tmp_path / "runs"
    assert main([
        "--dataset", dataset, "--config", str(config_path), "--data-dir", str(data.parent),
        "--save-dir", str(out), "--device", "cpu", "--rb", "0.6", "--gamma1", "0",
    ]) == 0
    selection_file, = out.glob("VIP-*-selection.json")
    meta = json.loads(selection_file.read_text())
    assert meta["sensor_budget"] == 2
    assert len(meta["selected_nodes"]) == 2
    assert set(meta["test_metrics"]) == {"mae", "rmse", "mape_percent"}
    assert all(np.isfinite(metric) for metric in meta["test_metrics"].values())
