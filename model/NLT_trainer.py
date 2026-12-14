import copy
import json
from pathlib import Path

import numpy as np
import torch

from lib.metrics import All_Metrics
from lib.utils import MaskedMAELoss, printt
from model.pruning import pruning_schedule, select_active


class PrioritizedReplayBuffer:
    """Keep historical samples with their masks and inverse-loss priorities."""

    def __init__(self, capacity, alpha, rng):
        self.capacity = capacity
        self.alpha = alpha
        self.rng = rng
        self.samples = []

    def make_room(self, count):
        """Sample and remove entries when the upcoming insertion would exceed capacity."""
        excess = len(self.samples) + count - self.capacity
        if excess <= 0:
            return []
        losses = np.array([sample[-1] for sample in self.samples], dtype=np.float64)
        # Softmax in log space implements P(S)^alpha with P(S) = 1 / loss(S).
        log_weights = -self.alpha * np.log(np.maximum(losses, 1e-8))
        weights = np.exp(log_weights - log_weights.max())
        selected = self.rng.choice(len(self.samples), excess, replace=False, p=weights / weights.sum())
        taken = [self.samples[i] for i in selected]
        selected = set(selected)
        self.samples = [sample for i, sample in enumerate(self.samples) if i not in selected]
        return taken

    def add(self, inputs, targets, variable_scores, parameter_scores, losses):
        masks = (variable_scores.detach().cpu().clone(), parameter_scores.detach().cpu().clone())
        for x, y, loss in zip(inputs, targets, losses, strict=True):
            self.samples.append((x.detach().cpu().clone(), y.detach().cpu().clone(), *masks, loss))


class NLT_Trainer:
    """Learn a nested sequence of masks for the sensing budget in Section 4.2.3."""

    def __init__(self, args, criterion, optimizer, model, train_loader, val_loader, test_loader, scaler, save):
        self.args = args
        self.criterion = criterion
        self.optimizer = optimizer
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.scaler = scaler
        self.save = Path(save)
        self.layers = [layer.attn for layer in (*model.attn_layers_t, *model.attn_layers_s)]
        self.rng = np.random.default_rng(args.seed)

    def _scores(self, nodes, parameters):
        return self.model.data_mask[nodes], torch.stack(
            [layer.parameter_mask[indices] for layer, indices in zip(self.layers, parameters)]
        )

    def _select(self, scores, param_scores, nodes, parameters, keep_nodes, keep_width):
        selected = select_active(scores, nodes, keep_nodes)
        selected_params = torch.stack(
            [select_active(score, active, keep_width) for score, active in zip(param_scores, parameters)]
        )
        return selected, selected_params

    def _predict(self, x, nodes, parameters, selected, selected_params):
        output = self.model(x, nodes, parameters, selected, selected_params)[0]
        return self.scaler.inverse_transform(output)

    def _sample_losses(self, prediction, target):
        errors = (prediction.detach() - target).abs().flatten(1)
        if isinstance(self.criterion, MaskedMAELoss):
            valid = target.flatten(1) != 0
            losses = errors.masked_fill(~valid, 0).sum(dim=1) / valid.sum(dim=1).clamp_min(1)
        else:
            losses = errors.mean(dim=1)
        return losses.cpu().tolist()

    @staticmethod
    def _regularizer(scores, sample_count):
        count = min(scores.shape[-1], sample_count)
        locations = torch.randperm(scores.shape[-1], device=scores.device)[:count]
        return scores[..., locations].abs().sum()

    def train_one_epoch(self, nodes, parameters, keep_nodes, keep_width, buffer):
        self.model.train()
        total = 0.0
        for x, y in self.train_loader:
            x = x.to(self.args.DEVICE)
            y = y[..., :1].to(self.args.DEVICE)
            self.optimizer.zero_grad()
            scores, param_scores = self._scores(nodes, parameters)
            selected, selected_params = self._select(
                scores, param_scores, nodes, parameters, keep_nodes, keep_width
            )
            prediction = self._predict(x, nodes, parameters, selected, selected_params)
            loss = self.criterion(prediction, y)

            if self.args.gamma2 and self.args.rand_num:
                loss = loss + self.args.gamma2 * self._regularizer(scores, self.args.rand_num)
            if self.args.gamma3 and self.args.param_rand_num:
                loss = loss + self.args.gamma3 * self._regularizer(param_scores, self.args.param_rand_num)

            count = min(len(x), self.args.replay_samples, buffer.capacity)
            if count and self.args.gamma1:
                replay_losses = []
                for old_x, old_y, old_scores, old_param_scores, _ in buffer.make_room(count):
                    replay_nodes, replay_params = self._select(
                        old_scores.to(x.device), old_param_scores.to(x.device),
                        nodes, parameters, keep_nodes, keep_width
                    )
                    replay_prediction = self._predict(
                        old_x[None].to(x.device), nodes, parameters, replay_nodes, replay_params
                    )
                    replay_losses.append(self.criterion(replay_prediction, old_y[None].to(x.device)))
                if replay_losses:
                    loss = loss + self.args.gamma1 * torch.stack(replay_losses).mean()
                buffer.add(
                    x[:count], y[:count], scores, param_scores,
                    self._sample_losses(prediction[:count], y[:count])
                )

            loss.backward()
            self.optimizer.step()
            total += loss.item()

        if not len(self.train_loader):
            raise ValueError("The training split is empty. Check the input data and window sizes.")
        return total / len(self.train_loader)

    @torch.no_grad()
    def _evaluate(self, loader, selected_nodes, selected_params, *, report_metrics=False):
        self.model.eval()
        total = 0.0
        predictions, targets = [], []
        for x, y in loader:
            # Only the fixed sensing subset is passed into the forecaster.
            x = x.to(self.args.DEVICE)[:, :, selected_nodes, :]
            y = y[..., :1].to(self.args.DEVICE)
            prediction = self.scaler.inverse_transform(self.model.predict_observed(x, selected_nodes, selected_params))
            total += self.criterion(prediction, y).item() * len(y)
            if report_metrics:
                predictions.append(prediction.cpu())
                targets.append(y.cpu())
        if not len(loader.dataset):
            raise ValueError("The evaluation split is empty. Check the input data and window sizes.")
        if not report_metrics:
            return total / len(loader.dataset)

        mae, rmse, mape, _ = All_Metrics(
            torch.cat(predictions), torch.cat(targets), self.args.mask_num_1, self.args.mask_num_2
        )
        return {"mae": float(mae), "rmse": float(rmse), "mape_percent": float(mape) * 100}

    def train(self, *, validation_only=False):
        nodes = torch.arange(self.model.num_nodes, device=self.args.DEVICE)
        parameters = torch.arange(self.model.model_dim, device=self.args.DEVICE).repeat(len(self.layers), 1)
        stages = pruning_schedule(
            self.model.num_nodes, self.model.model_dim, self.args.sensor_budget,
            self.args.rb, self.args.rp, self.model.num_heads
        )
        for stage, (keep_nodes, keep_width) in enumerate(stages, start=1):
            buffer = PrioritizedReplayBuffer(self.args.buffer_size, self.args.alpha, self.rng)
            best_loss = float("inf")
            best = None
            for epoch in range(self.args.prune_epochs):
                loss = self.train_one_epoch(nodes, parameters, keep_nodes, keep_width, buffer)
                with torch.no_grad():
                    selected_nodes, selected_params = self._select(
                        *self._scores(nodes, parameters), nodes, parameters, keep_nodes, keep_width
                    )
                val_loss = self._evaluate(self.val_loader, selected_nodes, selected_params)
                if val_loss < best_loss:
                    best_loss = val_loss
                    best = (
                        selected_nodes, selected_params, copy.deepcopy(self.model.state_dict()),
                        copy.deepcopy(self.optimizer.state_dict())
                    )
                printt(
                    f"VIP stage {stage}, epoch {epoch + 1}: nodes={keep_nodes}, "
                    f"key dimensions={keep_width}, train loss={loss:.6f}, val MAE={val_loss:.6f}"
                )
            if best is None:
                raise RuntimeError(f"No finite validation loss in pruning stage {stage}.")
            nodes, parameters, best_state, best_optimizer_state = best
            self.model.load_state_dict(best_state)
            self.optimizer.load_state_dict(best_optimizer_state)

        self.model.data_mask.requires_grad_(False)
        for layer in self.layers:
            layer.parameter_mask.requires_grad_(False)
        self.model.eval()
        torch.save(self.model.state_dict(), self.save)
        metadata = {
            "dataset": self.args.dataset,
            "seed": self.args.seed,
            "pretrained": self.args.pretrain,
            "sensor_budget": self.args.sensor_budget,
            "selected_nodes": nodes.tolist(),
            "parameter_indices": parameters.tolist(),
            "model_args": dict(self.args.model_args),
            "settings": {key: self.args[key] for key in (
                "rb", "rp", "lr", "batch_size", "buffer_size", "alpha", "gamma1", "gamma2", "gamma3",
                "rand_num", "param_rand_num", "replay_samples", "prune_epochs",
            )},
            "scaler": {"mean": float(self.scaler.mean), "std": float(self.scaler.std)},
            "validation_mae": best_loss,
        }
        if not validation_only:
            metadata["test_metrics"] = self._evaluate(self.test_loader, nodes, parameters, report_metrics=True)
            printt("Final test metrics:", metadata["test_metrics"])
        self.save.with_name(f"{self.save.stem}-selection.json").write_text(
            json.dumps(metadata, indent=2) + "\n"
        )
        return self.model
