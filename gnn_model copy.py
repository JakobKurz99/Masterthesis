import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv

class GraphSimplifierGNN(nn.Module):
    def __init__(self, node_feature_dim, edge_feature_dim, hidden_channels, num_layers, embedding_dim=128, dropout_rate=0.5):
        super(GraphSimplifierGNN, self).__init__()
        
        # Der Encoder skaliert jetzt auf die neue, größere Dimension
        self.node_encoder = nn.Linear(node_feature_dim, hidden_channels * 4) # Angepasst für 4 Heads
        
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        
        # Die Input-Dimension ist jetzt größer
        self.convs.append(GATv2Conv(hidden_channels * 4, hidden_channels, heads=4, edge_dim=edge_feature_dim))
        self.batch_norms.append(nn.BatchNorm1d(hidden_channels * 4))

        for _ in range(num_layers - 1):
            self.convs.append(GATv2Conv(hidden_channels * 4, hidden_channels, heads=4, edge_dim=edge_feature_dim))
            self.batch_norms.append(nn.BatchNorm1d(hidden_channels * 4))

        # Die Projektionsschicht muss ebenfalls die neue Größe kennen
        self.embedding_proj = nn.Linear(hidden_channels * 4, embedding_dim)
        self.dropout = nn.Dropout(p=dropout_rate)

    def forward(self, x, edge_index, edge_attr, batch=None):
        x = self.node_encoder(x)
        x = F.relu(x)
        
        for i in range(len(self.convs)):
            x_res = x
            x = self.convs[i](x, edge_index, edge_attr=edge_attr)
            x = self.batch_norms[i](x)
            
            x = x + x_res
            x = F.relu(x) 
            x = self.dropout(x)

        node_embeddings = self.embedding_proj(x)
        return F.normalize(node_embeddings, p=2, dim=-1)