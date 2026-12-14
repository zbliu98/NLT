import torch.nn as nn
import torch
import math
import torch.nn.functional as F
from .pruning import select_active


class SparseAttentionLayer(nn.Module):
    """Sparse Attention Layer with optional sparsity."""

    def __init__(self, args,model_dim, num_heads=8, mask=False, sparsity=0.1):
        super().__init__()
        self.args=args
        self.model_dim = model_dim
        self.num_heads = num_heads
        self.mask = mask
        self.sparsity = sparsity
        self.head_dim = model_dim // num_heads
        self.parameter_mask = nn.Parameter(
            torch.randn(model_dim), requires_grad=True
        )

        self.FC_Q = nn.Linear(model_dim, model_dim)
        self.FC_K = nn.Linear(model_dim, model_dim)
        self.FC_V = nn.Linear(model_dim, model_dim)
        self.out_proj = nn.Linear(model_dim, model_dim)


    def param_decision(self, mask, available_param_indices):
        active_count = available_param_indices.numel()
        remove = math.floor(self.args.rp * active_count / self.num_heads) * self.num_heads
        keep = max(self.num_heads, active_count - remove)
        return select_active(mask, available_param_indices, keep)

    def forward(self, query, key, value, available_param_indices, param_indices=None):
        scores = self.parameter_mask[available_param_indices]
        selected = (
            self.param_decision(scores, available_param_indices)
            if param_indices is None else param_indices
        )
        if not selected.numel() or selected.numel() % self.num_heads:
            raise ValueError("The selected attention width must be divisible by num_heads.")
        key_dim = selected.numel() // self.num_heads

        query = F.linear(query, self.FC_Q.weight[selected])
        key = F.linear(key, self.FC_K.weight[selected])
        value = self.FC_V(value) * self.parameter_mask

        def split_heads(tensor):
            return tensor.unflatten(-1, (self.num_heads, -1)).transpose(-2, -3)

        query, key, value = map(split_heads, (query, key, value))
        attention = torch.softmax(query @ key.transpose(-1, -2) / math.sqrt(key_dim), dim=-1)
        out = (attention @ value).transpose(-2, -3).flatten(-2)
        return self.out_proj(out), scores



class SelfAttentionLayer(nn.Module):
    def __init__(
        self, model_dim, args,feed_forward_dim=2048, num_heads=8, dropout=0, mask=False, sparsity=0.3
    ):
        super().__init__()

        self.attn = SparseAttentionLayer(args,model_dim, num_heads, mask, sparsity)
        self.feed_forward = nn.Sequential(
            nn.Linear(model_dim, feed_forward_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feed_forward_dim, model_dim),
        )
        self.ln1 = nn.LayerNorm(model_dim)
        self.ln2 = nn.LayerNorm(model_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, available_param_indices, dim=-2, param_indices=None):
        x = x.transpose(dim, -2)
        residual = x
        out,param_mask = self.attn(x, x, x, available_param_indices, param_indices)
        out = self.dropout1(out)
        out = self.ln1(residual + out)
        residual = out
        out = self.feed_forward(out)
        out = self.dropout2(out)
        out = self.ln2(residual + out)
        out = out.transpose(dim, -2)
        return out,param_mask


class STSF(nn.Module):
    def __init__(
        self,
        args,
        num_nodes,
        in_steps=12,
        out_steps=12,
        steps_per_day=288,
        input_dim=3,
        output_dim=1,
        input_embedding_dim=24,
        tod_embedding_dim=24,
        dow_embedding_dim=24,
        spatial_embedding_dim=0,
        adaptive_embedding_dim=80,
        feed_forward_dim=256,
        num_heads=4,
        num_layers=3,
        dropout=0.1,
        use_mixed_proj=True,
        sparsity=1.0,
    ):
        super().__init__()
        self.args = args
        self.num_nodes = num_nodes
        self.in_steps = in_steps
        self.out_steps = out_steps
        self.steps_per_day = steps_per_day
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.input_embedding_dim = input_embedding_dim
        self.tod_embedding_dim = tod_embedding_dim
        self.dow_embedding_dim = dow_embedding_dim
        self.spatial_embedding_dim = spatial_embedding_dim
        self.adaptive_embedding_dim = adaptive_embedding_dim

        self.sensed_nodes = getattr(args, "sensor_budget", math.ceil(num_nodes / 10))

        self.model_dim = (
            input_embedding_dim
            + tod_embedding_dim
            + dow_embedding_dim
            + spatial_embedding_dim
            + adaptive_embedding_dim
        )
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.use_mixed_proj = use_mixed_proj

        self.input_proj = nn.Linear(input_dim, input_embedding_dim)
        if tod_embedding_dim > 0:
            self.tod_embedding = nn.Embedding(steps_per_day, tod_embedding_dim)
        if dow_embedding_dim > 0:
            self.dow_embedding = nn.Embedding(7, dow_embedding_dim)
        if spatial_embedding_dim > 0:
            self.node_emb = nn.Parameter(
                torch.empty(self.num_nodes, self.spatial_embedding_dim)
            )
            nn.init.xavier_uniform_(self.node_emb)

        if adaptive_embedding_dim > 0:
            self.adaptive_embedding = nn.init.xavier_uniform_(
                nn.Parameter(torch.empty(in_steps, num_nodes, adaptive_embedding_dim))
            )


        self.output_proj = nn.Linear(
            in_steps * self.model_dim, out_steps * output_dim
        )

        self.attn_layers_t = nn.ModuleList(
            [
                SelfAttentionLayer(
                    self.model_dim, args,feed_forward_dim, num_heads, dropout, sparsity=sparsity
                )
                for _ in range(num_layers)
            ]
        )

        self.attn_layers_s = nn.ModuleList(
            [
                SelfAttentionLayer(
                    self.model_dim, args,feed_forward_dim, num_heads, dropout, sparsity=sparsity
                )
                for _ in range(num_layers)
            ]
        )

        graph = None
        if args.adj is not None:
            graph = args.adj.detach().clone()
            graph.fill_diagonal_(1)
            inv_degree = graph.sum(dim=-1).rsqrt()
            graph = inv_degree[:, None] * graph * inv_degree[None, :]
        self.register_buffer("adj", graph, persistent=False)
        self.data_mask = nn.Parameter(
            torch.randn(num_nodes) if graph is None else graph.sum(dim=-1)
        )
        self.FC1 = nn.Linear(adaptive_embedding_dim, adaptive_embedding_dim * 4)

    def decision(self, scores, available_indices):
        count = available_indices.numel()
        keep = max(self.sensed_nodes, count - max(1, math.floor(self.args.rb * count)))
        return select_active(scores, available_indices, min(count, keep))

    def forward(self, x, available_indices, available_param_indices, indices=None, param_indices=None):
        if indices is None:
            indices = self.decision(self.data_mask[available_indices], available_indices)
        forecast, scores = self._forecast(x[:, :, indices, :], indices, available_param_indices, param_indices)
        return forecast, self.data_mask[available_indices], scores

    @torch.no_grad()
    def predict_observed(self, x, selected_nodes, parameter_indices):
        """Forecast all nodes from normalized inputs at the fixed sensing subset."""
        if self.training:
            raise ValueError("Call model.eval() before forecasting.")
        if x.ndim != 4 or x.shape[2] != len(selected_nodes):
            raise ValueError("Expected (batch, time, selected nodes, features) in the saved node order.")
        return self._forecast(x, selected_nodes, parameter_indices, parameter_indices)[0]

    def _forecast(self, x, indices, available_param_indices, param_indices):
        batch_size = x.shape[0]

        # embedding
        if self.tod_embedding_dim > 0:
            tod = x[..., 1]
        if self.dow_embedding_dim > 0:
            dow = x[..., 2]

        x = x[..., : self.input_dim]
        x = self.input_proj(x)
        features = [x]

        if self.tod_embedding_dim > 0:
            tod_emb = self.tod_embedding(
                ((tod * self.steps_per_day).long())
            )
            features.append(tod_emb)
        if self.dow_embedding_dim > 0:
            dow_emb = self.dow_embedding(
                dow.long()
            )
            features.append(dow_emb)
        if self.spatial_embedding_dim > 0:
            spatial_emb = self.node_emb[indices].expand(
                batch_size, self.in_steps, indices.numel(), self.spatial_embedding_dim
            )
            features.append(spatial_emb)
        if self.adaptive_embedding_dim > 0:
            adp_emb = self.adaptive_embedding.expand(
                size=(batch_size, *self.adaptive_embedding.shape)
            )
            adp_emb = adp_emb[:, :, indices]
            features.append(adp_emb)

        x = torch.cat(features, dim=-1)
        scores = []
        layers = [(layer, 1) for layer in self.attn_layers_t]
        layers += [(layer, 2) for layer in self.attn_layers_s]
        for i, (layer, axis) in enumerate(layers):
            selected = None if param_indices is None else param_indices[i]
            x, layer_scores = layer(x, available_param_indices[i], dim=axis, param_indices=selected)
            scores.append(layer_scores)

        # Project both endpoints with the same learned map and propagate to all nodes.
        embedding = self.FC1(self.adaptive_embedding)
        bridge = F.gelu(embedding[:, indices] @ embedding.transpose(1, 2))
        if self.adj is not None:
            bridge = bridge + self.data_mask[indices, None] * self.adj[indices]
        else:
            # The graph-free forward path uses only the learned bridge. A
            # straight-through scale gives selected scores a forecasting gradient.
            location_scores = self.data_mask[indices, None]
            bridge = bridge * (1 + (location_scores - location_scores.detach()))
        x = torch.einsum("bthd,thn->btnd", x, bridge)

        out = x.transpose(1, 2)
        out = out.reshape(
            batch_size, self.num_nodes, self.in_steps * self.model_dim
        )
        out = self.output_proj(out).view(
            batch_size, self.num_nodes, self.out_steps, self.output_dim
        )
        out = out.transpose(1, 2)

        return out, torch.stack(scores)


