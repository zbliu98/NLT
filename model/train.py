import argparse
from datetime import datetime
import math
from pathlib import Path
import sys

# Preserve the original `cd model && python train.py` entry point.
ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from easydict import EasyDict
import torch
import yaml

from lib.data_prepare import get_dataloaders_from_index_data, load_graph
from lib.utils import MaskedMAELoss, printt, seed_everything
from model.base_trainer import base_Trainer
from model.NLT_trainer import NLT_Trainer
from model.stsf import STSF
from model.stsf_base import STSF_base


DATASETS = ("METRLA", "PEMSBAY", "PEMS04", "PEMS08", "AQI")


def build_parser():
    parser = argparse.ArgumentParser(description="Train VIP for forecasting with chosen variables.")
    parser.add_argument("-d", "--dataset", type=str.upper, choices=DATASETS, default="PEMS08")
    parser.add_argument("--config", type=Path, default=ROOT / "model" / "STSF.yaml")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--save-dir", type=Path, default=ROOT / "saved_models")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N (visible GPU index)")
    parser.add_argument("-g", "--gpu_num", type=int, help="Legacy alias for --device cuda:N")
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--deployment-ratio", type=float, default=0.10)
    budget.add_argument("--sensor-budget", type=int)
    parser.add_argument("--rb", type=float, default=0.10, help="Variable pruning rate")
    parser.add_argument("--rp", type=float, default=0.05, help="Attention key dimension pruning rate")
    parser.add_argument("--buffer-size", type=int, default=288 * 7)
    parser.add_argument("--alpha", type=float, default=0.6, help="Replay priority exponent")
    parser.add_argument("--gamma1", type=float, default=1.0, help="Replay loss weight")
    parser.add_argument("--gamma2", type=float, default=1.0, help="Variable regularization weight")
    parser.add_argument("--gamma3", type=float, default=1.0, help="Parameter regularization weight")
    parser.add_argument("--rand-num", "--rand_num", type=int, default=2, help="Variable mask L1 samples")
    parser.add_argument("--param-rand-num", type=int, default=1, help="Parameter mask L1 samples per layer")
    parser.add_argument("--replay-samples", type=int, default=3, help="Maximum stored samples per batch")
    parser.add_argument("--prune-epochs", type=int, default=1, help="Training epochs per pruning stage")
    parser.add_argument("--lr", type=float, help="Override the learning rate in YAML")
    parser.add_argument("--batch-size", type=int, help="Override the batch size in YAML")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pretrain", action="store_true", help="Train a full-sensing base forecaster first")
    parser.add_argument("--validation-only", action="store_true", help="Skip test metrics for tuning runs")
    return parser


def main(argv=None):
    parser = build_parser()
    cli = parser.parse_args(argv)
    with cli.config.open() as stream:
        config = yaml.safe_load(stream)
    if cli.dataset not in config:
        parser.error(f"{cli.dataset} is missing from {cli.config}")
    args = EasyDict(config[cli.dataset])
    args.update({k: v for k, v in vars(cli).items() if v is not None})

    if not 0 < cli.deployment_ratio <= 1:
        parser.error("--deployment-ratio must be in (0, 1]")
    args.sensor_budget = (
        math.ceil(cli.deployment_ratio * args.num_nodes) if cli.sensor_budget is None else cli.sensor_budget
    )
    if not 1 <= args.sensor_budget <= args.num_nodes:
        parser.error(f"--sensor-budget must be in [1, {args.num_nodes}]")
    if not 0 < args.rb < 1 or not 0 <= args.rp < 1:
        parser.error("Use 0 < --rb < 1 and 0 <= --rp < 1")
    if min(args.buffer_size, args.replay_samples, args.rand_num, args.param_rand_num) < 0:
        parser.error("Replay and regularization sizes must be nonnegative")
    if args.prune_epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        parser.error("Epochs, batch size and learning rate must be positive")
    if not all(math.isfinite(v) and v >= 0 for v in (args.alpha, args.gamma1, args.gamma2, args.gamma3)):
        parser.error("Alpha and gamma weights must be finite and nonnegative")

    device = cli.device
    if cli.gpu_num is not None:
        if device != "auto":
            parser.error("--gpu_num and --device cannot be combined")
        device = f"cuda:{cli.gpu_num}"
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA is not available. Use --device cpu or --device auto.")
    args.DEVICE = torch.device(device)
    seed_everything(cli.seed)

    data_path = cli.data_dir / cli.dataset
    args.adj = None if cli.dataset == "AQI" else load_graph(
        str(data_path / f"{cli.dataset}.csv"), args.num_nodes
    ).to(args.DEVICE)
    trainset, train, val, testset, test, scaler = get_dataloaders_from_index_data(
        args, str(data_path), tod=args.time_of_day, dow=args.day_of_week, batch_size=args.batch_size
    )
    args.mask_num_1 = None if args.mask_num_1 == "None" else args.mask_num_1
    criterion = MaskedMAELoss() if cli.dataset in ("METRLA", "AQI") else torch.nn.L1Loss()
    cli.save_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{cli.dataset}-seed{cli.seed}-{datetime.now():%Y%m%d-%H%M%S-%f}"

    def optimizer(model):
        return torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, eps=1e-8)

    network = STSF(args, **args.model_args).to(args.DEVICE)
    if args.pretrain:
        base = STSF_base(args, **args.model_args).to(args.DEVICE)
        trainer = base_Trainer(
            args, criterion, optimizer(base), base, trainset, train, val, testset, test,
            scaler, log=None, clip_grad=None, max_epochs=args.max_epochs,
            early_stop=args.early_stop, verbose=1, save=cli.save_dir / f"base-{tag}.pt",
        )
        base = trainer.train(evaluate_test=False)
        network.load_state_dict(base.state_dict(), strict=False)

    mode = "pretrained" if args.pretrain else "scratch"
    trainer = NLT_Trainer(
        args, criterion, optimizer(network), network, train, val, test, scaler,
        cli.save_dir / f"VIP-{mode}-{tag}.pt"
    )
    trainer.train(validation_only=args.validation_only)
    printt("Saved weights:", trainer.save)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
