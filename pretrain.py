import torch
import torch.optim as optim
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
import numpy as np
import random
import os
import pandas as pd

from gnn_model import GraphSimplifierGNN
from data_loader import load_graph
from torch_geometric.transforms import RandomLinkSplit

# Die test-Funktion bleibt unverändert
def test(model, data, device):
    """
    Berechnet den AUC-Score für einen gegebenen Datensplit (val oder test).
    """
    model.eval()
    with torch.no_grad():
        node_embeddings = model(data.x, data.edge_index, data.edge_attr)
        edge_label_index = data.edge_label_index
        edge_label = data.edge_label
        scores = (node_embeddings[edge_label_index[0]] * node_embeddings[edge_label_index[1]]).sum(dim=1)
    return roc_auc_score(edge_label.cpu(), scores.cpu())

def pretrain():
    # --- 1. Reproduzierbarkeit sicherstellen ---
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # --- 2. NEU: Globale Feature-Analyse (identisch zu finetune.py) ---
    print("Schritt 1: Scanne alle Dateien für globale Features...")
    # Definiere die Pfade, die für die Skalierung berücksichtigt werden sollen
    training_stages_paths = [
        ('./PMM_Input_Detailed_Cell', './PMM_Output_GT_Cell'),
        ('./PMM_Input_Detailed_Stack', './PMM_Output_GT_Stack'),
        ('./PMM_Input_Detailed_Module', './PMM_Output_GT_Module'),
        ('./PMM_Input_Detailed_Pack', './PMM_Output_GT_Pack')
    ]
    all_paths = [p for stage_paths in training_stages_paths for p in stage_paths]
    all_dfs = {p: pd.read_csv(os.path.join(p, "nodes.csv"), header=0, dtype={'cell_idx': str, 'stack_idx': str, 'module_idx': str}) for p in all_paths if os.path.exists(os.path.join(p, "nodes.csv"))}
    all_nodes_df = pd.concat(all_dfs.values(), ignore_index=True).drop_duplicates()
    all_edge_dfs = {p: pd.read_csv(os.path.join(p, "edges.csv"), header=0, dtype={'cell_idx': str, 'stack_idx': str, 'module_idx': str}) for p in all_paths if os.path.exists(os.path.join(p, "edges.csv"))}
    all_edges_df = pd.concat(all_edge_dfs.values(), ignore_index=True).drop_duplicates()

    # Erstelle relative Features
    if 'cell_idx' in all_nodes_df.columns:
        all_nodes_df['cell_idx_numeric'] = pd.to_numeric(all_nodes_df['cell_idx'], errors='coerce')
        mean_x = all_nodes_df.groupby('cell_idx_numeric')['x_mm'].transform('mean')
        mean_z = all_nodes_df.groupby('cell_idx_numeric')['z_mm'].transform('mean')
        all_nodes_df['rel_x_mm'] = all_nodes_df['x_mm'] - mean_x
        all_nodes_df['rel_z_mm'] = all_nodes_df['z_mm'] - mean_z

    # Berechne globale Scalers
    node_numeric_cols = ['x_mm', 'z_mm', 'mass_kg', 'c_th_JK', 'rel_x_mm', 'rel_z_mm']
    edge_numeric_cols = ['dx_mm', 'dz_mm', 'length_mm', 'r_th_K_W', 'r_el_Ohm']
    node_scalers = {col: {'mean': all_nodes_df[col].mean(), 'std': all_nodes_df[col].std()} for col in node_numeric_cols if col in all_nodes_df.columns and all_nodes_df[col].std() > 0}
    edge_scalers = {col: {'mean': all_edges_df[col].mean(), 'std': all_edges_df[col].std()} for col in edge_numeric_cols if col in all_edges_df.columns and all_edges_df[col].std() > 0}

    # --- 3. Lade den Pack-Graphen mit den globalen Scalers ---
    graph_path = './PMM_Input_Detailed_Pack'
    print(f"\nLade Graphen '{graph_path}' mit globalen Features für Pre-Training...")
    # GEÄNDERT: Übergib die Scalers an die Ladefunktion
    data = load_graph(graph_path, node_scalers, edge_scalers)[0]
    
    device = torch.device('cpu')
    torch.cuda.is_available = lambda : False  # erzwingt CPU-Modus global

    
    # --- 4. Daten aufteilen mit RandomLinkSplit ---
    # (Dieser Teil bleibt unverändert)
    transform = RandomLinkSplit(is_undirected=True, num_val=0.1, num_test=0.1,
                                add_negative_train_samples=False,
                                disjoint_train_ratio=0.2) 
    train_data, val_data, test_data = transform(data)
    train_data, val_data, test_data = train_data.to(device), val_data.to(device), test_data.to(device)

    node_feature_dim = train_data.x.shape[1]
    edge_feature_dim = train_data.edge_attr.shape[1]
    
    # Modell-Konfiguration (bleibt unverändert)
    model = GraphSimplifierGNN(
        node_feature_dim=node_feature_dim, edge_feature_dim=edge_feature_dim,
        hidden_channels=384, num_layers=4, embedding_dim=384
    ).to(device) # Dropout ist im Pre-Training nicht unbedingt nötig

    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # --- 5. Angepasste Trainingsschleife ---
    # (Dieser Teil bleibt unverändert)
    best_val_auc = 0
    patience = 10
    patience_counter = 0
    
    print("\nBeginne Pre-Training mit Validierung...")
    for epoch in range(1, 201):
        model.train()
        optimizer.zero_grad()
        node_embeddings = model(train_data.x, train_data.edge_index, train_data.edge_attr)
        pos_edge_index_for_loss = train_data.edge_index
        neg_edge_index_for_loss = torch.randint(0, train_data.num_nodes, pos_edge_index_for_loss.size(), dtype=torch.long, device=device)
        pos_score = (node_embeddings[pos_edge_index_for_loss[0]] * node_embeddings[pos_edge_index_for_loss[1]]).sum(dim=1)
        neg_score = (node_embeddings[neg_edge_index_for_loss[0]] * node_embeddings[neg_edge_index_for_loss[1]]).sum(dim=1)
        loss = F.binary_cross_entropy_with_logits(pos_score, torch.ones_like(pos_score)) + \
               F.binary_cross_entropy_with_logits(neg_score, torch.zeros_like(neg_score))
        loss.backward()
        optimizer.step()
        
        if epoch % 5 == 0:
            val_auc = test(model, val_data, device)
            print(f"Epoch {epoch:03d}, Loss: {loss:.4f}, Val AUC: {val_auc:.4f}")
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                patience_counter = 0
                print(f"  -> Neuer bester Val AUC: {best_val_auc:.4f}. Speichere Modell...")
                torch.save(model.state_dict(), 'gnn_structural.pth')
            else:
                patience_counter += 1
            if patience_counter >= patience:
                print(f"Keine Verbesserung seit {patience} Validierungs-Epochen. Breche Training ab.")
                break
    
    print("\nLade bestes Modell und teste auf dem Test-Set...")
    model.load_state_dict(torch.load('gnn_structural.pth'))
    test_auc = test(model, test_data, device)
    print(f"Finale Performance auf dem Test-Set - Test AUC: {test_auc:.4f}")
    
    print("Pre-Training abgeschlossen.")

if __name__ == '__main__':
    pretrain()