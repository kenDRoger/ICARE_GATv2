import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GATv2Conv, global_mean_pool


class WeightedGATv2Conv(GATv2Conv):

    def forward(self, x, edge_index, edge_weight=None,
                return_attention_weights=None):
        H, C = self.heads, self.out_channels
        x_l = self.lin_l(x).view(-1, H, C)
        x_r = x_l if self.share_weights else self.lin_r(x).view(-1, H, C)
        edge_attr = None
        if getattr(self, 'edge_feature', False) and edge_weight is not None:
            m = float(edge_weight.max().detach()) if edge_weight.numel() else 1.0
            edge_weight = edge_weight / m if m > 0 else edge_weight
            edge_attr = edge_weight.view(-1, 1).float()
        alpha = self.edge_updater(edge_index, x=(x_l, x_r), edge_attr=edge_attr)
        self._w = edge_weight
        out = self.propagate(edge_index, x=(x_l, x_r), alpha=alpha)
        out = out.view(-1, H * C) if self.concat else out.mean(dim=1)
        if self.bias is not None:
            out = out + self.bias
        if return_attention_weights:
            return out, (edge_index, alpha)
        return out

    def message(self, x_j, alpha):
        out = x_j * alpha.unsqueeze(-1)
        w = self._w
        if w is not None:
            out = out * w.view(-1, 1, 1)
        return out


class MILPool(nn.Module):

    def __init__(self, dim, heads=1):
        super().__init__()
        self.heads = int(heads)
        self.V = nn.Linear(dim, dim, bias=True)
        self.U = nn.Linear(dim, dim, bias=True)
        self.w = nn.Linear(dim, heads, bias=False)

    def forward(self, emb, bag_pids):
        import torch
        gate = torch.tanh(self.V(emb)) * torch.sigmoid(self.U(emb))
        a = torch.softmax(self.w(gate), dim=0)
        bag_logits = []
        watches = []
        uniq, inv = torch.unique(bag_pids, return_inverse=True, sorted=True)
        heads = a.T
        for b in range(uniq.size(0)):
            idx = (inv == b).nonzero(as_tuple=True)[0]
            ab = a.index_select(0, idx).t()
            hb = emb.index_select(0, idx)
            bag_logits.append((ab @ hb).sum(0).mean())
            if self.training and ab.numel() <= 64:
                watches.append(ab.detach())
        l = torch.stack(bag_logits)
        w = (torch.stack(watches) if len(watches) == uniq.size(0)
             and self.training else None)
        return l, w


class GATv2Model(nn.Module):

    def __init__(self, in_channels=8, hidden=64, n_layers=2, n_heads=4,
                 dropout=0.2, negative_slope=0.2, weighted=True,
                 edge_feature=False, mil_heads=0):
        super().__init__()
        self.dropout = dropout
        self.weighted = weighted
        self.edge_feature = bool(edge_feature) and weighted
        conv_cls = WeightedGATv2Conv if weighted else GATv2Conv
        convs = []
        in_dim = in_channels
        for l in range(n_layers):
            concat = l < n_layers - 1
            convs.append(conv_cls(in_dim, hidden, heads=n_heads,
                                  concat=concat, dropout=dropout,
                                  negative_slope=negative_slope,
                                  add_self_loops=False,
                                  edge_dim=1 if self.edge_feature else None))
            in_dim = hidden * n_heads if concat else hidden
        self.convs = nn.ModuleList(convs)
        for conv in self.convs:
            conv.edge_feature = self.edge_feature
        self.classifier = nn.Linear(hidden, 1)
        self.mil_heads = int(mil_heads or 0)
        if self.mil_heads:
            self.mil = MILPool(hidden, self.mil_heads)

    def forward(self, x, edge_index, edge_weight=None, batch=None,
                return_attention=False, bag_pids=None):
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        attention = None
        for i, conv in enumerate(self.convs):
            last = i == len(self.convs) - 1
            if last and return_attention:
                out, attention = conv(x, edge_index, edge_weight,
                                      return_attention_weights=True)
            elif self.weighted:
                out = conv(x, edge_index, edge_weight)
            else:
                out = conv(x, edge_index)
            if not last:
                out = torch.relu(out)
                out = F.dropout(out, p=self.dropout, training=self.training)
                x = out
        clip_logit = self.classifier(out).squeeze(-1)
        if self.mil_heads:
            emb = out
            bag_logits, watch = self.mil(emb, bag_pids)
            prob = torch.sigmoid(bag_logits)
            if return_attention and watch is not None:
                return prob, attention, watch
            if return_attention:
                return prob, attention
            return prob
        pooled = global_mean_pool(out, batch)
        prob = torch.sigmoid(self.classifier(pooled)).squeeze(-1)
        if return_attention:
            return prob, attention
        return prob
