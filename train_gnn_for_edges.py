import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
import numpy as np
import random
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
import warnings

from gnn_model import GraphSimplifierGNN
from data_loader import load_graph

warnings.filterwarnings("ignore")

# create_labels und sample_hard_negatives bleiben unverändert
def create_labels(nodes_det_df, nodes_gt_df):
    cluster_labels = -np.ones(len(nodes_det_df), dtype=int)
    id_columns = ['module_idx', 'stack_idx', 'cell_idx', 'type']
    for col in id_columns:
        if col in nodes_det_df.columns and col in nodes_gt_df.columns:
            nodes_det_df = nodes_det_df.copy(); nodes_gt_df = nodes_gt_df.copy()
            nodes_det_df[col] = nodes_det_df[col].astype(str); nodes_gt_df[col] = nodes_gt_df[col].astype(str)
    for name, group_gt in nodes_gt_df.groupby(id_columns):
        if group_gt.empty: continue
        mask = pd.Series(True, index=nodes_det_df.index)
        for i, col_name in enumerate(id_columns):
            if col_name in nodes_det_df.columns: mask &= (nodes_det_df[col_name] == name[i])
        group_det = nodes_det_df[mask]
        if group_det.empty: continue
        det_coords = group_det[['x_mm', 'z_mm']].values; gt_coords = group_gt[['x_mm', 'z_mm']].values
        original_gt_indices = group_gt.index.values
        kdtree = cKDTree(gt_coords)
        _, nearest_gt_idx_in_subset = kdtree.query(det_coords, k=1)
        if np.isscalar(nearest_gt_idx_in_subset): nearest_gt_idx_in_subset = np.array([nearest_gt_idx_in_subset])
        assigned_labels = original_gt_indices[nearest_gt_idx_in_subset]
        cluster_labels[group_det.index] = assigned_labels
    return torch.tensor(cluster_labels, dtype=torch.long)

def sample_hard_negatives(positive_pairs, embeddings, num_neg_samples, k=15):
    num_supernodes = embeddings.shape[0]
    if num_supernodes <= 1 or len(positive_pairs) == 0: return []
    tree = cKDTree(embeddings.cpu().numpy())
    _, indices = tree.query(embeddings.cpu().numpy(), k=min(k + 1, num_supernodes))
    existing_edges = set(map(tuple, positive_pairs)); existing_edges.update(set((v, u) for u, v in positive_pairs))
    hard_negatives = set()
    nodes_in_positives = list(set(positive_pairs.flatten()))
    max_tries = num_neg_samples * 10; tries = 0
    while len(hard_negatives) < num_neg_samples and tries < max_tries:
        tries += 1
        u = random.choice(nodes_in_positives)
        possible_neighbors = indices[u][1:]
        if len(possible_neighbors) == 0: continue
        v = random.choice(possible_neighbors)
        if u != v and tuple(sorted((u, v))) not in existing_edges:
            hard_negatives.add(tuple(sorted((u, v))))
    return [list(pair) for pair in hard_negatives]

class EdgeClassifierHead(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 1024), nn.ReLU(), nn.BatchNorm1d(1024), nn.Dropout(0.4),
            nn.Linear(1024, 512), nn.ReLU(), nn.BatchNorm1d(512), nn.Dropout(0.4),
            nn.Linear(512, 256), nn.ReLU(), nn.BatchNorm1d(256), nn.Dropout(0.3),
            nn.Linear(256, 1)
        )
    def forward(self, x): return self.mlp(x)

def train_edge_classifier():
    print("Starte stabiles Block-Training mit GNN Fine-Tuning...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    GNN_MODEL_PATH = './gnn_finetuned_pack_final.pth'
    EMBEDDING_DIM = 384
    TRAINING_STAGES = [
        {'name': 'Cell',   'path': ('./PMM_Input_Detailed_Cell', './PMM_Output_GT_Cell'),   'epochs': 150, 'lr_head': 0.001,  'lr_gnn': 1e-6},
        {'name': 'Stack',  'path': ('./PMM_Input_Detailed_Stack', './PMM_Output_GT_Stack'),  'epochs': 150, 'lr_head': 0.001,  'lr_gnn': 1e-6},
        {'name': 'Module', 'path': ('./PMM_Input_Detailed_Module', './PMM_Output_GT_Module'), 'epochs': 200, 'lr_head': 0.0005, 'lr_gnn': 5e-7},
        {'name': 'Pack',   'path': ('./PMM_Input_Detailed_Pack', './PMM_Output_GT_Pack'),   'epochs': 250, 'lr_head': 0.0002, 'lr_gnn': 2e-7}
    ]
    
    print("Lade den vortrainierten GNN (Knoten-Experte)...")
    sample_data, _, _ = load_graph(TRAINING_STAGES[-1]['path'][0])
    node_dim, edge_dim = sample_data.x.shape[1], sample_data.edge_attr.shape[1]
    gnn_model = GraphSimplifierGNN(node_feature_dim=node_dim, edge_feature_dim=edge_dim, hidden_channels=384, num_layers=4, embedding_dim=EMBEDDING_DIM).to(device)
    gnn_model.load_state_dict(torch.load(GNN_MODEL_PATH, map_location=device, weights_only=True))
    
    edge_classifier_head = EdgeClassifierHead(input_dim=EMBEDDING_DIM * 4).to(device)
    
    optimizer = optim.Adam([
        {'params': gnn_model.parameters(), 'lr': TRAINING_STAGES[0]['lr_gnn']},
        {'params': edge_classifier_head.parameters(), 'lr': TRAINING_STAGES[0]['lr_head']}
    ], weight_decay=1e-5)

    scheduler = ReduceLROnPlateau(optimizer, 'max', factor=0.5, patience=15, verbose=True)
    loss_fn = nn.BCEWithLogitsLoss()

    for stage in TRAINING_STAGES:
        print(f"\n{'='*25} BEGINNE STUFE: {stage['name']} {'='*25}")
        optimizer.param_groups[0]['lr'] = stage['lr_gnn']
        optimizer.param_groups[1]['lr'] = stage['lr_head']
        print(f"Lernraten: GNN={stage['lr_gnn']}, Head={stage['lr_head']}")
            
        print(f"Erstelle Datensatz für Stufe '{stage['name']}'...")
        detailed_path, gt_path = stage['path']
        data, nodes_det_df, _ = load_graph(detailed_path)
        _, nodes_gt_df, edges_gt_df = load_graph(gt_path)
        data.y = create_labels(nodes_det_df, nodes_gt_df)
        data.num_clusters = len(nodes_gt_df)
        data = data.to(device)

        # KORREKTUR: Initialisiere DataLoader-Variablen
        train_loader, val_loader = None, None

        for epoch in range(1, stage['epochs'] + 1):
            
            # NEU: Datenblock alle 10 Epochen neu erstellen
            if (epoch - 1) % 10 == 0:
                print(f"--- Epoche {epoch}: Erstelle neuen Datenblock ---")
                gnn_model.eval() # GNN in Eval-Modus für stabile Embeddings
                edge_classifier_head.eval()

                with torch.no_grad():
                    detailed_embeddings = gnn_model(data.x, data.edge_index, data.edge_attr)
                    num_supernodes = data.num_clusters
                    supernode_embeddings = torch.zeros((num_supernodes, EMBEDDING_DIM), device=device)
                    node_counts = torch.bincount(data.y[data.y != -1], minlength=num_supernodes).float().clamp(min=1).unsqueeze(1)
                    supernode_embeddings.index_add_(0, data.y[data.y != -1], detailed_embeddings[data.y != -1])
                    supernode_embeddings = supernode_embeddings / node_counts
                    
                    stage_features, stage_labels = [], []
                    if not edges_gt_df.empty:
                        positive_pairs = edges_gt_df[['source', 'target']].values
                        for sid, tid in positive_pairs:
                            emb_s, emb_t = supernode_embeddings[sid], supernode_embeddings[tid]
                            stage_features.append(torch.cat([emb_s, emb_t, emb_s * emb_t, torch.abs(emb_s - emb_t)]))
                            stage_labels.append(1.0)
                        
                        num_negatives = len(positive_pairs) * 3
                        hard_neg_pairs = sample_hard_negatives(positive_pairs, supernode_embeddings.detach(), num_negatives)

                        for u, v in hard_neg_pairs:
                            emb_u, emb_v = supernode_embeddings[u], supernode_embeddings[v]
                            stage_features.append(torch.cat([emb_u, emb_v, emb_u * emb_v, torch.abs(emb_u - emb_v)]))
                            stage_labels.append(0.0)

                    if not stage_features: continue

                    X = torch.stack(stage_features)
                    y = torch.tensor(stage_labels, device=device).view(-1, 1)
                    
                    # KORREKTUR: Zurück zum stabilen train_test_split
                    X_train, X_val, y_train, y_val = train_test_split(
                        X, y, test_size=0.2, random_state=42, 
                        stratify=y.cpu() if len(torch.unique(y)) > 1 else None
                    )
                    train_dataset = TensorDataset(X_train, y_train)
                    val_dataset = TensorDataset(X_val, y_val)
                    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)
                    val_loader = DataLoader(val_dataset, batch_size=256)
                    print(f"Neuer Block: Training mit {len(X_train)} Beispielen, Validierung mit {len(X_val)}.")

            # eigentliches Training
            if not train_loader: continue # Überspringe, falls keine Daten generiert wurden
            
            gnn_model.train() # Modelle in den Trainingsmodus
            edge_classifier_head.train()
            
            total_loss = 0
            for features, labels in train_loader:
                optimizer.zero_grad()
                logits = edge_classifier_head(features)
                loss = loss_fn(logits, labels)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            if epoch % 10 == 0:
                edge_classifier_head.eval()
                val_preds, val_labels = [], []
                with torch.no_grad():
                    for features, labels in val_loader:
                        logits = edge_classifier_head(features)
                        val_preds.append(torch.sigmoid(logits).cpu())
                        val_labels.append(labels.cpu())
                
                val_auc = 0.5
                if len(val_labels) > 0 and len(torch.cat(val_labels).unique()) > 1:
                    val_auc = roc_auc_score(torch.cat(val_labels), torch.cat(val_preds))

                print(f"Stufe '{stage['name']}' | Epoche {epoch:3d}/{stage['epochs']} | Train Loss: {total_loss/len(train_loader):.4f} | Val AUC: {val_auc:.4f}")
                scheduler.step(val_auc)

    torch.save(gnn_model.state_dict(), 'gnn_finetuned_for_edges_stable.pth')
    torch.save(edge_classifier_head.state_dict(), 'edge_classifier_head_v4_stable.pth')
    print("\nModelle erfolgreich trainiert und als '..._stable.pth' gespeichert. ✅")

if __name__ == '__main__':
    train_edge_classifier()