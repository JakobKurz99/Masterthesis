import torch
import torch.optim as optim
import torch.nn.functional as F
from gnn_model import GraphSimplifierGNN
from data_loader import load_graph
from torch_geometric.utils import negative_sampling
from tqdm import tqdm

def pretrain():
    graph_paths = [
        './PMM_Input_Detailed_Cell', './PMM_Input_Detailed_Stack',
        './PMM_Input_Detailed_Module', './PMM_Input_Detailed_Pack'
    ]
    print("Lade Graphen für Pre-Training...")
    all_data = [load_graph(p)[0] for p in graph_paths]
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    node_feature_dim = all_data[0].x.shape[1]
    edge_feature_dim = all_data[0].edge_attr.shape[1]
    
    HIDDEN_CHANNELS = 256
    NUM_LAYERS = 4
    EMBEDDING_DIM = 384

    model = GraphSimplifierGNN(
        node_feature_dim=node_feature_dim, edge_feature_dim=edge_feature_dim,
        hidden_channels=HIDDEN_CHANNELS, num_layers=NUM_LAYERS,
        embedding_dim=EMBEDDING_DIM # GEÄNDERT: embedding_dim statt num_clusters
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=0.001)

    print("Beginne Pre-Training...")
    for epoch in range(1, 51):
        model.train()
        total_loss = 0
        train_loop = tqdm(all_data, desc=f"Pre-Train Epoch {epoch}/50", leave=False)
        for data in train_loop:
            data = data.to(device)
            optimizer.zero_grad()
            
            # GEÄNDERT: Das Modell gibt direkt die normalisierten Embeddings zurück.
            node_embeddings = model(data.x, data.edge_index, data.edge_attr)
            
            pos_edge_index = data.edge_index
            neg_edge_index = negative_sampling(pos_edge_index, num_nodes=data.num_nodes, force_undirected=True)
            
            # Die Dot-Produkt-Logik für den contrastive loss bleibt gleich
            pos_score = (node_embeddings[pos_edge_index[0]] * node_embeddings[pos_edge_index[1]]).sum(dim=1)
            neg_score = (node_embeddings[neg_edge_index[0]] * node_embeddings[neg_edge_index[1]]).sum(dim=1)
            
            loss = F.binary_cross_entropy_with_logits(pos_score, torch.ones_like(pos_score)) + \
                   F.binary_cross_entropy_with_logits(neg_score, torch.zeros_like(neg_score))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        avg_loss = total_loss / len(all_data)
        print(f"Epoch {epoch:03d}, Contrastive Loss: {avg_loss:.4f}")
    
    # GEÄNDERT: Wir speichern jetzt auch die embedding_proj Schicht mit
    keys_to_save = ['node_encoder', 'convs', 'batch_norms', 'embedding_proj']
    state_dict_to_save = {key: val for key, val in model.state_dict().items() if key.split('.')[0] in keys_to_save}
    torch.save(state_dict_to_save, 'gnn_structural.pth')
    print("Pre-Training abgeschlossen.")

if __name__ == '__main__':
    pretrain()