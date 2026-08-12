"""2-layer Graph Attention Network for illicit/licit transaction classification."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv


class GAT(nn.Module):
    def __init__(self, in_channels, hidden_channels=64, heads=4, num_classes=2, dropout=0.3):
        super().__init__()
        self.dropout = dropout
        self.gat1 = GATConv(in_channels, hidden_channels, heads=heads, dropout=dropout)
        self.gat2 = GATConv(hidden_channels * heads, hidden_channels, heads=1,
                             concat=False, dropout=dropout)
        self.lin = nn.Linear(hidden_channels, num_classes)

    def forward(self, x, edge_index, return_attention=False):
        x = F.dropout(x, p=self.dropout, training=self.training)
        if return_attention:
            x, (edge_index_1, alpha_1) = self.gat1(x, edge_index, return_attention_weights=True)
        else:
            x = self.gat1(x, edge_index)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        if return_attention:
            x, (edge_index_2, alpha_2) = self.gat2(x, edge_index, return_attention_weights=True)
        else:
            x = self.gat2(x, edge_index)
        x = F.elu(x)

        out = self.lin(x)

        if return_attention:
            return out, {
                "layer1": (edge_index_1, alpha_1),
                "layer2": (edge_index_2, alpha_2),
            }
        return out
