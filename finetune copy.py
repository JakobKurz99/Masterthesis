import warnings
warnings.filterwarnings("ignore")
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.tensorboard import SummaryWriter
from torch_geometric.loader import DataLoader
from tqdm import tqdm
import os
import pandas as pd
import numpy as np
from sklearn.metrics import adjusted_rand_score
from sklearn.cluster import KMeans
from scipy.spatial import cKDTree
import random

from gnn_model import GraphSimplifierGNN
from data_loader import load_graph

def create_labels(nodes_det_df, nodes_gt_df):
    # VOLLSTÄNDIGER CODE AUS DEINER LETZTEN DATEI
    cluster_labels = -np.ones(len(nodes_det_df), dtype=int)
    id_columns = ['module_idx', 'stack_idx', 'cell_idx', 'type']
    for col in id_columns:
        if col in nodes_det_df.columns and col in nodes_gt_df.columns:
            nodes_det_df[col] = nodes_det_df[col].astype(str); nodes_gt_df[col] = nodes_gt_df[col].astype(str)
    for name, group_gt in nodes_gt_df.groupby(id_columns):
        if group_gt.empty: continue
        mask = pd.Series(True, index=nodes_det_df.index)
        for i, col_name in enumerate(id_columns): mask &= (nodes_det_df[col_name] == name[i])
        group_det = nodes_det_df[mask]
        if group_det.empty: continue
        det_coords = group_det[['x_mm', 'z_mm']].values; gt_coords = group_gt[['x_mm', 'z_mm']].values
        original_gt_indices = group_gt.index.values
        kdtree = cKDTree(gt_coords)
        _, nearest_gt_idx_in_subset = kdtree.query(det_coords)
        assigned_labels = original_gt_indices[nearest_gt_idx_in_subset]
        cluster_labels[group_det.index] = assigned_labels
    return torch.tensor(cluster_labels, dtype=torch.long)

def sample_triplets(labels, num_triplets=4096):
    # VOLLSTÄNDIGER CODE AUS DEINER LETZTEN DATEI
    labels = labels.cpu(); valid_indices = torch.where(labels != -1)[0]
    if len(valid_indices) < 2: return None, None, None
    num_samples = min(num_triplets, len(valid_indices)); anchor_indices = valid_indices[torch.randint(0, len(valid_indices), (num_samples,))]
    positive_indices, negative_indices = [], []
    for anchor_idx in anchor_indices:
        anchor_label = labels[anchor_idx]
        pos_mask = (labels == anchor_label) & (torch.arange(len(labels)) != anchor_idx); possible_positives = torch.where(pos_mask)[0]
        if len(possible_positives) > 0: positive_indices.append(possible_positives[torch.randint(0, len(possible_positives), (1,))])
        else: continue
        neg_mask = (labels != anchor_label) & (labels != -1); possible_negatives = torch.where(neg_mask)[0]
        if len(possible_negatives) > 0: negative_indices.append(possible_negatives[torch.randint(0, len(possible_negatives), (1,))])
        else: positive_indices.pop(); continue
    final_anchor_indices = anchor_indices[:len(positive_indices)]
    if not positive_indices: return None, None, None
    return final_anchor_indices, torch.tensor(positive_indices), torch.tensor(negative_indices)

def evaluate_clustering_performance(model, loader, device):
    # VOLLSTÄNDIGER CODE AUS DEINER LETZTEN DATEI
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            node_embeddings = model(data.x, data.edge_index, data.edge_attr).cpu().numpy()
            nodes_df_raw = data.nodes_df[0]
            nodes_df_copy = nodes_df_raw.copy()
            if len(node_embeddings) != len(nodes_df_copy):
                print(f"WARNUNG: Längen-Mismatch in Evaluation. Embeddings: {len(node_embeddings)}, DataFrame: {len(nodes_df_copy)}")
                continue
            nodes_df_copy['embedding'] = list(node_embeddings)
            true_labels = data.y.cpu().numpy()
            predicted_labels = -np.ones(len(true_labels), dtype=int)
            global_label_offset = 0
            grouping_keys = ['module_idx', 'stack_idx', 'cell_idx', 'type']
            valid_grouping_keys = [key for key in grouping_keys if key in nodes_df_copy.columns]
            for _, group in nodes_df_copy.groupby(valid_grouping_keys):
                if group.empty: continue
                group_indices = group.index.values
                embeddings_in_group = np.vstack(group['embedding'].values)
                gt_labels_in_group = true_labels[group_indices]
                valid_gt_mask = gt_labels_in_group != -1
                num_true_clusters = len(np.unique(gt_labels_in_group[valid_gt_mask]))
                if num_true_clusters < 1 or len(embeddings_in_group) < num_true_clusters: continue
                kmeans = KMeans(n_clusters=num_true_clusters, random_state=42, n_init='auto')
                local_labels = kmeans.fit_predict(embeddings_in_group)
                predicted_labels[group_indices] = local_labels + global_label_offset
                global_label_offset += num_true_clusters
            valid_mask = (true_labels != -1)
            all_preds.append(predicted_labels[valid_mask])
            all_labels.append(true_labels[valid_mask])
    if not all_labels or len(all_labels[0]) == 0: return 0.0
    final_preds = np.concatenate(all_preds); final_labels = np.concatenate(all_labels)
    if len(final_preds) == 0: return 0.0
    return adjusted_rand_score(final_preds, final_labels)


def run_cross_validation(all_data_dict, pack_stage, loss_fn, writer, device, weight_decay, grad_clip):
    # VOLLSTÄNDIGER CODE AUS DEINER LETZTEN DATEI
    print(f"\n{'='*25} BEGINNE CROSS-VALIDATION: Pack {'='*25}")
    pack_data = all_data_dict['Pack']
    unique_modules = torch.unique(pack_data.module_indices).tolist()
    if len(unique_modules) < 2:
        print("\nWARNUNG: Cross-Validation nicht möglich..."); return [0.0]
    num_folds = len(unique_modules)
    fold_results = []
    for fold in range(num_folds):
        val_module_id = unique_modules[fold]; train_module_ids = [m for m in unique_modules if m != val_module_id]
        print(f"\n--- Fold {fold+1}/{num_folds} | Val-Modul: {val_module_id} ---")
        model = GraphSimplifierGNN(
            node_feature_dim=all_data_dict['Cell'].x.shape[1], edge_feature_dim=all_data_dict['Cell'].edge_attr.shape[1],
            hidden_channels=384, num_layers=4, embedding_dim=384, dropout_rate=0.5
        ).to(device)
        model.load_state_dict(torch.load('gnn_warmed_up.pth', map_location=device))
        optimizer = optim.Adam(model.parameters(), lr=pack_stage['lr'], weight_decay=weight_decay)
        scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=10)
        train_mask = torch.isin(pack_data.module_indices, torch.tensor(train_module_ids)); val_mask = (pack_data.module_indices == val_module_id)
        train_fold_data = pack_data.subgraph(train_mask); val_fold_data = pack_data.subgraph(val_mask)
        train_fold_data.nodes_df = pack_data.nodes_df.iloc[train_mask.numpy()].reset_index(drop=True)
        val_fold_data.nodes_df = pack_data.nodes_df.iloc[val_mask.numpy()].reset_index(drop=True)
        train_loader = DataLoader([train_fold_data], batch_size=1, shuffle=True); val_loader = DataLoader([val_fold_data], batch_size=1, shuffle=False)
        best_fold_ari = -1.0; patience_counter = 0
        for epoch in range(1, pack_stage['epochs'] + 1):
            model.train(); total_train_loss = 0; num_batches = 0
            for data in train_loader:
                data = data.to(device); optimizer.zero_grad()
                node_embeddings = model(data.x, data.edge_index, data.edge_attr)
                anchors_idx, positives_idx, negatives_idx = sample_triplets(data.y)
                if anchors_idx is None or len(anchors_idx) == 0: continue
                loss = loss_fn(node_embeddings[anchors_idx], node_embeddings[positives_idx], node_embeddings[negatives_idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step(); total_train_loss += loss.item(); num_batches += 1
            avg_train_loss = total_train_loss / num_batches if num_batches > 0 else 0
            if epoch % 10 == 0 or epoch == pack_stage['epochs']:
                current_ari = evaluate_clustering_performance(model, val_loader, device)
                scheduler.step(current_ari)
                current_lr = optimizer.param_groups[0]['lr']
                print(f"Fold {fold+1} | Epoche {epoch:03d}/{pack_stage['epochs']} | LR: {current_lr:.1e} | "
                      f"Train Loss: {avg_train_loss:.4f} | Val ARI: {current_ari:.4f}")
                writer.add_scalar(f'Fold_{fold+1}/Loss/train', avg_train_loss, epoch)
                writer.add_scalar(f'Fold_{fold+1}/ARI/validation', current_ari, epoch)
                if current_ari > best_fold_ari:
                    best_fold_ari = current_ari; patience_counter = 0
                    print(f"  -> Neuer bester Fold-ARI: {best_fold_ari:.4f}. Speichere temporäres Modell...")
                    torch.save(model.state_dict(), f"gnn_finetuned_pack_fold_{fold+1}.pth")
                else:
                    patience_counter += 1
                if patience_counter >= pack_stage['patience']:
                    print(f"  -> Early Stopping! Keine Verbesserung seit {pack_stage['patience']} Epochen.")
                    break
        fold_results.append(best_fold_ari)
        print(f"Fold {fold+1} abgeschlossen. Bester Validierungs-ARI: {best_fold_ari:.4f}")
    return fold_results

def finetune():
    # --- 1. Setup & Konfiguration ---
    seed = 42; random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    # +++ HIER PRÜFUNGEN HINZUFÜGEN +++
    use_cuda = torch.cuda.is_available()
    device = torch.device('cuda' if use_cuda else 'cpu')
    print(f"=========================================")
    print(f"CUDA verfügbar: {use_cuda}")
    if use_cuda:
        print(f"Aktives Gerät: {torch.cuda.get_device_name(0)}")
        print(f"Anzahl GPUs: {torch.cuda.device_count()}")
    print(f"Skript wird ausgeführt auf: {device}")
    print(f"=========================================")
    # +++++++++++++++++++++++++++++++++++++
    writer = SummaryWriter('runs/finetune_cv_final')
    
    WEIGHT_DECAY = 5e-4
    GRAD_CLIP = 1.0
    
    training_stages = [
        {'name': 'Cell',   'path': ('./PMM_Input_Detailed_Cell', './PMM_Output_GT_Cell'),   'epochs': 250, 'lr': 0.0003, 'patience': 15},
        {'name': 'Stack',  'path': ('./PMM_Input_Detailed_Stack', './PMM_Output_GT_Stack'),  'epochs': 200, 'lr': 0.0003, 'patience': 15},
        {'name': 'Module', 'path': ('./PMM_Input_Detailed_Module', './PMM_Output_GT_Module'), 'epochs': 250, 'lr': 0.0002, 'patience': 15},
        {'name': 'Pack',   'path': ('./PMM_Input_Detailed_Pack', './PMM_Output_GT_Pack'),   'epochs': 300, 'lr': 0.0001, 'patience': 20}
    ]

    # --- 2. Lade alle Trainingsdaten mit lokaler Skalierung ---
    print("Lade alle Trainingsdaten (mit lokaler Skalierung)...")
    all_data_dict = {}
    for stage in tqdm(training_stages, desc="Lade Stufen"):
        detailed_path, gt_path = stage['path']
        # KORREKTUR: Aufruf OHNE globale scalers für die performante lokale Skalierung
        data, nodes_det_df, _ = load_graph(detailed_path)
        _, nodes_gt_df, _ = load_graph(gt_path) 
        data.y = create_labels(nodes_det_df, nodes_gt_df)
        data.nodes_df = nodes_det_df
        data.module_indices = torch.tensor(pd.to_numeric(nodes_det_df['module_idx'], errors='coerce').fillna(0).values, dtype=torch.long)
        all_data_dict[stage['name']] = data

    # --- 3. Initialisiere Modell und lade Pre-Training ---
    data_sample = all_data_dict['Cell']
    model = GraphSimplifierGNN(
        node_feature_dim=data_sample.x.shape[1], edge_feature_dim=data_sample.edge_attr.shape[1],
        hidden_channels=384, num_layers=4, embedding_dim=384, dropout_rate=0.5
    ).to(device)
    try:
        model.load_state_dict(torch.load('gnn_structural.pth', map_location=device), strict=False)
        print("Vortrainierte Gewichte erfolgreich geladen.")
    except Exception as e:
        print(f"WARNUNG: Kein Pre-Training gefunden oder Gewichte passen nicht: {e}")
    loss_fn = torch.nn.TripletMarginLoss(margin=0.5, p=2)

    # --- 4. Kumulatives, stufenweises Training ---
    print("\nBeginne stufenweises Fine-Tuning...")
    # KORREKTUR: Optimizer wird nur EINMAL initialisiert
    optimizer = optim.Adam(model.parameters(), lr=training_stages[0]['lr'], weight_decay=WEIGHT_DECAY)
    
    for stage in training_stages:
        if stage['name'] == 'Pack':
            torch.save(model.state_dict(), 'gnn_warmed_up.pth')
            fold_results = run_cross_validation(all_data_dict, stage, loss_fn, writer, device, WEIGHT_DECAY, GRAD_CLIP)
            
            mean_ari = np.mean(fold_results); std_ari = np.std(fold_results)
            print(f"\n{'='*25} CROSS-VALIDATION ABGESCHLOSSEN {'='*25}")
            print(f"ARI-Scores pro Fold: {[round(r, 4) for r in fold_results]}")
            print(f"Durchschnittlicher Validierungs-ARI: {mean_ari:.4f} ± {std_ari:.4f}")
            writer.add_hparams({'lr': stage['lr']}, {'hparam/mean_ari': mean_ari})
            break
            
        print(f"\n{'='*25} BEGINNE STUFE: {stage['name']} {'='*25}")
        # KORREKTUR: Nur die Lernrate wird angepasst
        for param_group in optimizer.param_groups: param_group['lr'] = stage['lr']
            
        scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=stage['patience'])
        data_for_stage = all_data_dict[stage['name']]
        train_loader = DataLoader([data_for_stage], batch_size=1, shuffle=True)
        val_loader = DataLoader([data_for_stage], batch_size=1, shuffle=False)
        best_ari = -1.0
        
        for epoch in range(1, stage['epochs'] + 1):
            model.train(); total_loss = 0; num_batches = 0
            for data in train_loader:
                data = data.to(device); optimizer.zero_grad()
                node_embeddings = model(data.x, data.edge_index, data.edge_attr)
                
                # KORREKTUR: Robustere Prüfung für Triplets
                anchors_idx, positives_idx, negatives_idx = sample_triplets(data.y)
                if anchors_idx is None or len(anchors_idx) == 0: continue
                
                loss = loss_fn(node_embeddings[anchors_idx], node_embeddings[positives_idx], node_embeddings[negatives_idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                optimizer.step(); total_loss += loss.item(); num_batches += 1
            
            if epoch % 10 == 0 or epoch == stage['epochs']:
                avg_loss = total_loss / num_batches if num_batches > 0 else 0
                diagnostic_ari = evaluate_clustering_performance(model, val_loader, device)
                current_lr = optimizer.param_groups[0]['lr']
                print(f"Stufe '{stage['name']}' | Epoche {epoch:03d}/{stage['epochs']} | LR: {current_lr:.1e} | "
                      f"Train Loss: {avg_loss:.4f} | Diagnostic ARI: {diagnostic_ari:.4f}")
                writer.add_scalar(f'Stage_{stage["name"]}/Loss', avg_loss, epoch)
                writer.add_scalar(f'Stage_{stage["name"]}/ARI', diagnostic_ari, epoch)
                writer.add_scalar(f'Stage_{stage["name"]}/LR', current_lr, epoch)
                scheduler.step(diagnostic_ari)
                if diagnostic_ari > best_ari:
                    best_ari = diagnostic_ari
                    print(f"  -> Neuer bester ARI: {best_ari:.4f}. Speichere Modell für diese Stufe...")
                    torch.save(model.state_dict(), f"gnn_finetuned_{stage['name'].lower()}.pth")
        
        print(f"Stufe '{stage['name']}' abgeschlossen. Bestes Modell wird für nächste Stufe übernommen.")

    # --- Finales Modell trainieren ---
    print("\nTrainiere finales Modell auf dem gesamten Pack-Datensatz...")
    model.load_state_dict(torch.load('gnn_warmed_up.pth', map_location=device))
    optimizer = optim.Adam(model.parameters(), lr=training_stages[-1]['lr'], weight_decay=WEIGHT_DECAY)
    full_pack_loader = DataLoader([all_data_dict['Pack']], batch_size=1, shuffle=True)
    for epoch in tqdm(range(1, 150), desc="Finales Training"):
        model.train()
        for data in full_pack_loader:
            data = data.to(device); optimizer.zero_grad()
            node_embeddings = model(data.x, data.edge_index, data.edge_attr)
            anchors_idx, positives_idx, negatives_idx = sample_triplets(data.y)
            if anchors_idx is None or len(anchors_idx) == 0: continue
            loss = loss_fn(node_embeddings[anchors_idx], node_embeddings[positives_idx], node_embeddings[negatives_idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
    torch.save(model.state_dict(), 'gnn_finetuned_pack_final.pth')
    print("Finales Modell auf allen Pack-Daten trainiert und gespeichert.")
    writer.close()

if __name__ == '__main__':
    finetune()