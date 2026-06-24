import torch
import torch.nn.functional as F
from torch.nn import Linear, BatchNorm1d, Parameter, Dropout
from torch_geometric.nn import GCNConv, GATv2Conv

class SimpleGNN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels=256, out_channels=2, dropout=0.5):
        super(SimpleGNN, self).__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.bn1 = BatchNorm1d(hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels)
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        return x

class HybridGNN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels=256, out_channels=2, heads=4, dropout=0.5):
        super(HybridGNN, self).__init__()
        self.dropout = dropout
        
        # Structural 
        self.gcn = GCNConv(in_channels, hidden_channels)
        self.bn1 = BatchNorm1d(hidden_channels)
        
        # Attention
        self.gat = GATv2Conv(hidden_channels, out_channels, heads=heads, concat=False)
        self.gcn2 = GCNConv(hidden_channels, out_channels)
        
        # Residual projection
        self.residual_proj = Linear(in_channels, out_channels)
        
        # Learnable fusion
        self.alpha = Parameter(torch.tensor(0.5))

    def forward(self, x, edge_index):
        h1 = self.gcn(x, edge_index)
        h1 = self.bn1(h1)
        h1 = F.relu(h1)
        h1 = F.dropout(h1, p=self.dropout, training=self.training)
        
        out_gcn = self.gcn2(h1, edge_index)
        out_gat = self.gat(h1, edge_index)
        
        fused = self.alpha * out_gcn + (1 - self.alpha) * out_gat
        
        # Add residual
        out = fused + self.residual_proj(x)
        return out
