import torch.nn as nn
import torch
import math
import torch.nn.functional as F
from torch import autograd
import numpy as np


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
        abs_param_matrix = torch.abs(mask)

        assert mask.numel() > 0, "Mask is empty!"
        assert len(available_param_indices) > 0, "available_param_indices is empty!"

        sorted_values, sorted_indices = torch.sort(abs_param_matrix)
        self.num_selected = int(round(self.args.rp * len(available_param_indices)))

        if self.num_selected % self.num_heads != 0:
            self.num_selected = (self.num_selected // self.num_heads) * self.num_heads
        self.num_selected = max(self.num_selected, self.num_heads)

        # select the smallest values then set 0s
        selected_indices = sorted_indices[:self.num_selected]

        new_mask = torch.ones_like(abs_param_matrix)
        new_mask[selected_indices] = 0

        new_mask = new_mask.view_as(mask)

        assert new_mask.numel() > 0, "new_mask is empty!"
        assert not torch.isnan(new_mask).any(), "new_mask contains NaN!"
        assert new_mask.size() == mask.size(), f"new_mask size {new_mask.size()} does not match mask size {mask.size()}!"

        inter_indices = torch.nonzero(new_mask).squeeze(-1).long()
        real_indices = available_param_indices[inter_indices]
        return real_indices

    def forward(self, query, key, value,available_param_indice,param_indice=None):
        param_mask=self.parameter_mask[available_param_indice]
        assert available_param_indice.max() < self.parameter_mask.size(0), (
            f"available_param_indices max value ({available_param_indice.max()}) exceeds parameter_mask size ({self.parameter_mask.size(0)})!"
        )
        assert available_param_indice.min() >= 0, "available_param_indices contains negative values!"

        if param_indice==None: #if training on current samples
            real_indices = self.param_decision(param_mask,available_param_indice)

        else: #if training on replayed samples
            real_indices=param_indice

        assert real_indices.max() < self.FC_Q.weight.size(0), (
            f"real_indices max value ({real_indices.max()}) exceeds FC_Q weight size ({self.FC_Q.weight.size(0)})!"
        )

        sparse_weight_q = self.FC_Q.weight[real_indices, :]
        sparse_weight_k = self.FC_K.weight[:, real_indices]

        query = F.linear(query, sparse_weight_q)
        key = F.linear(key, sparse_weight_k.T)
        value = self.FC_V(value)
        key = key.transpose(-1, -2)
        attn_score = (query @ key) / self.head_dim**0.5
        attn_score = torch.softmax(attn_score, dim=-1)
        out = attn_score @ value
        out *= self.parameter_mask.unsqueeze(0).unsqueeze(0).unsqueeze(0)
        out = self.out_proj(out)

        return out,param_mask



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

    def forward(self, x, available_param_indice,dim=-2, param_indice=None):
        x = x.transpose(dim, -2)
        residual = x
        out,param_mask = self.attn(x, x, x,available_param_indice,param_indice)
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

        self.sensed_nodes = num_nodes // 10
        if num_nodes % 10 != 0:
            self.sensed_nodes += 1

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

        if args.adj is not None:
            mean_values = torch.mean(args.adj, -1)
            min_val = torch.min(mean_values)
            max_val = torch.max(mean_values)
            normalized_values = (mean_values - min_val) / (max_val - min_val)
            self.data_mask = nn.Parameter(
                normalized_values, requires_grad=True
            )
            self.adj = args.adj
        else:
            self.adj = nn.Parameter(
                torch.randn(self.num_nodes, self.num_nodes), requires_grad=True
            )
            self.data_mask = nn.Parameter(
                torch.randn(self.num_nodes), requires_grad=True
            )

        self.FC1 = nn.Linear(adaptive_embedding_dim, adaptive_embedding_dim * 4)
        self.FC2 = nn.Linear(adaptive_embedding_dim, adaptive_embedding_dim * 4)

        self.FC = nn.Linear(self.num_nodes, self.num_nodes)
    def decision(self, mask, available_indices):
        abs_param_matrix = torch.abs(mask)
        flat_mask = abs_param_matrix.view(-1)
        sorted_values, sorted_indices = torch.sort(flat_mask)
        num_selected = max(1, int(self.args.rb * len(available_indices)))  #based on current available nodes
        selected_indices = sorted_indices[:num_selected]
        new_mask = torch.ones_like(flat_mask)
        new_mask[selected_indices] = 0
        indices = torch.nonzero(new_mask).squeeze(-1).long()
        real_indices = available_indices[indices]
        return real_indices

    def forward(self, x, available_indices,available_param_indices,indices=None,  param_indices=None):

        batch_size = x.shape[0]
        data_mask = self.data_mask[available_indices]
        if indices is None: # if training current samples
            indices = self.decision(data_mask,available_indices)  # selected nodes based on learnable node vector: self.data_mask
        x = x[:, :, indices, :]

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
            spatial_emb = self.node_emb.expand(
                batch_size, self.in_steps, *self.node_emb.shape
            )
            features.append(spatial_emb)
        if self.adaptive_embedding_dim > 0:
            adp_emb = self.adaptive_embedding.expand(
                size=(batch_size, *self.adaptive_embedding.shape)
            )
            adp_emb = adp_emb[:, :, indices]
            features.append(adp_emb)

        x = torch.cat(features, dim=-1)
        count=0
        param_mask_lists=[]

        param_count=0
        if param_indices==None: # if training on current samples
            for attn in self.attn_layers_t:
                x,param_mask = attn(x, available_param_indices[param_count],dim=1)
                param_count+=1
                param_mask_lists.append(param_mask)
            for attn in self.attn_layers_s:
                x,param_mask = attn(x, available_param_indices[param_count],dim=2)
                param_count += 1
                param_mask_lists.append(param_mask)
        else: # if training on replayed samples
            for attn in self.attn_layers_t:
                x,param_mask = attn(x, available_param_indices[param_count],dim=1,param_indice=param_indices[count])
                count+=1
                param_count += 1
                param_mask_lists.append(param_mask)
            for attn in self.attn_layers_s:
                x,param_mask = attn(x, available_param_indices[param_count],dim=2,param_indice=param_indices[count])
                count += 1
                param_count += 1
                param_mask_lists.append(param_mask)

        param_masks = torch.stack(param_mask_lists, 0)

        # embedding-based extrapolation
        cur_adaptive_embedding = self.FC1(self.adaptive_embedding[:, indices, :])
        adp_g = F.gelu((torch.matmul(cur_adaptive_embedding, self.FC2(self.adaptive_embedding).transpose(1, 2))))
        if self.args.adj is not None:
            transfer_g = self.data_mask[indices].unsqueeze(1) * self.adj[indices]
            adp_transfer_g = adp_g + transfer_g
            x = torch.einsum('bnhd,nht->bntd', x, adp_transfer_g)
        else:
            transfer_g = self.data_mask[indices].unsqueeze(1) * self.adj[indices]
            adp_transfer_g = adp_g + transfer_g
            x = torch.einsum('bnhd,nht->bntd', x, adp_transfer_g)

        out = x.transpose(1, 2)
        out = out.reshape(
            batch_size, self.num_nodes, self.in_steps * self.model_dim
        )
        out = self.output_proj(out).view(
            batch_size, self.num_nodes, self.out_steps, self.output_dim
        )
        out = out.transpose(1, 2)

        return out, data_mask,param_masks


