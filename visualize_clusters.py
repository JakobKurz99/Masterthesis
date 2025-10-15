import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from scipy.spatial import cKDTree, ConvexHull
from matplotlib.patches import Rectangle

# Importiere deine eigenen Module
from gnn_model import GraphSimplifierGNN
from data_loader import load_graph 

# Diese Hilfsfunktion wird jetzt benötigt, um die wahren Labels zu erstellen
def create_labels(nodes_det_df, nodes_gt_df):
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
    return cluster_labels

def visualize_cell_clusters_HYBRID():
    print("Starte hybriden Visualisierungsprozess...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # --- 1. Pfade und Konfiguration ---
    MODEL_PATH = './gnn_finetuned_cell.pth'
    DETAILED_GRAPH_PATH = './PMM_Input_Detailed_Cell'
    GT_GRAPH_PATH = './PMM_Output_GT_Cell'
    OUTPUT_IMAGE_PATH = './cell_clustering_HYBRID_visualization.png'

    # --- 2. Daten laden ---
    # (Keine Änderungen hier)
    print("Lade Graphendaten...")
    data_det, nodes_det_df, _ = load_graph(DETAILED_GRAPH_PATH)
    _, nodes_gt_df, _ = load_graph(GT_GRAPH_PATH)
    data_det = data_det.to(device)

    # --- 3. Modell laden und Embeddings berechnen ---
    # (Keine Änderungen hier)
    print("Lade Modell und berechne alle Embeddings...")
    model = GraphSimplifierGNN(
        node_feature_dim=data_det.x.shape[1],
        edge_feature_dim=data_det.edge_attr.shape[1],
        hidden_channels=256, num_layers=4, embedding_dim=384, dropout_rate=0.5
    ).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    with torch.no_grad():
        all_node_embeddings = model(data_det.x, data_det.edge_index, data_det.edge_attr).cpu().numpy()

    # --- 4. Clustering und Mapping ---
    # (Keine Änderungen hier)
    print("Beginne gruppiertes Clustering und KORREKTES Label-Mapping...")
    final_mapped_labels = -np.ones(len(nodes_det_df), dtype=int)

    for node_type, group_det in nodes_det_df.groupby('type'):
        print(f"  - Verarbeite Typ: '{node_type}'...")
        group_gt = nodes_gt_df[nodes_gt_df['type'] == node_type]
        if len(group_gt) < 1 or len(group_det) < len(group_gt): continue
        num_clusters = len(group_gt)
        indices_det_group = group_det.index.values
        embeddings_det_group = all_node_embeddings[indices_det_group]
        kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init='auto').fit(embeddings_det_group)
        predicted_centers = kmeans.cluster_centers_
        true_labels_all = create_labels(nodes_det_df, nodes_gt_df)
        true_labels_group = true_labels_all[indices_det_group]
        true_centers, true_center_ids = [], []
        for gt_id in np.unique(true_labels_group):
            if gt_id == -1: continue
            mask = (true_labels_group == gt_id)
            true_centers.append(embeddings_det_group[mask].mean(axis=0))
            true_center_ids.append(gt_id)
        true_centers = np.array(true_centers); true_center_ids = np.array(true_center_ids)
        if len(true_centers) == 0: continue
        nn = NearestNeighbors(n_neighbors=1).fit(true_centers)
        _, nearest_true_center_indices = nn.kneighbors(predicted_centers)
        real_gt_ids = true_center_ids[nearest_true_center_indices.flatten()]
        mapping = {kmeans_label: real_gt_id for kmeans_label, real_gt_id in enumerate(real_gt_ids)}
        local_labels = kmeans.labels_
        mapped_labels_for_group = np.array([mapping.get(label, -1) for label in local_labels])
        final_mapped_labels[indices_det_group] = mapped_labels_for_group

    # --- 5. Plot erstellen mit HYBRIDEM Ansatz ---
    print("Generiere finalen Plot mit hybriden Cluster-Grenzen...")
    fig, ax = plt.subplots(1, 1, figsize=(20, 10))
    
    unique_clusters = np.unique(final_mapped_labels[final_mapped_labels != -1])
    cmap = plt.get_cmap('tab20')
    color_map_dict = {label: cmap(i % cmap.N) for i, label in enumerate(unique_clusters)}

    for cluster_id in unique_clusters:
        mask = (final_mapped_labels == cluster_id)
        if not np.any(mask): continue
        
        points = nodes_det_df.loc[mask, ['x_mm', 'z_mm']].values
        
        # --- NEUE HYBRID-LOGIK ---
        # Prüfe, ob die Punkte quasi auf einer Linie liegen
        # np.linalg.matrix_rank prüft, ob die Daten 2D (Rang 2) oder 1D (Rang 1) sind
        is_flat = len(points) < 3 or np.linalg.matrix_rank(np.cov(points.T)) < 2

        if is_flat:
            # Für flache/lineare Cluster: Verwende ein einfaches Rechteck
            x_min_cluster, x_max_cluster = points[:, 0].min() - 5, points[:, 0].max() + 5
            z_min_cluster, z_max_cluster = points[:, 1].min() - 5, points[:, 1].max() + 5
            
            rect = Rectangle((x_min_cluster, z_min_cluster), x_max_cluster - x_min_cluster, z_max_cluster - z_min_cluster,
                             facecolor=color_map_dict[cluster_id], alpha=0.15, zorder=0)
            ax.add_patch(rect)
            ax.plot([x_min_cluster, x_max_cluster, x_max_cluster, x_min_cluster, x_min_cluster],
                    [z_min_cluster, z_min_cluster, z_max_cluster, z_max_cluster, z_min_cluster],
                    color='black', linewidth=0.8, linestyle='-', zorder=1)
        else:
            # Für flächige 2D-Cluster: Verwende die passgenaue Konvexe Hülle
            hull = ConvexHull(points)
            ax.fill(points[hull.vertices, 0], points[hull.vertices, 1],
                    facecolor=color_map_dict[cluster_id], alpha=0.15, zorder=0)
            ax.plot(points[hull.vertices, 0], points[hull.vertices, 1], color='black', linewidth=0.8, zorder=1)
            ax.plot([points[hull.vertices[-1], 0], points[hull.vertices[0], 0]],
                    [points[hull.vertices[-1], 1], points[hull.vertices[0], 1]], color='black', linewidth=0.8, zorder=1)

    # Die restlichen Plot-Befehle bleiben gleich
    ax.scatter(nodes_det_df['x_mm'], nodes_det_df['z_mm'], c=final_mapped_labels, cmap='tab20', s=40, edgecolors='black', linewidth=0.2, zorder=2)
    ax.scatter(nodes_gt_df['x_mm'], nodes_gt_df['z_mm'], marker='*', s=500, c='red', edgecolors='black', label='Superknoten (Ground-Truth Position)', zorder=3)
    
    ax.set_title('GNN-Cluster (pro Typ) gemappt auf Ground-Truth-Superknoten', fontsize=16)
    ax.set_xlabel('x_mm'); ax.set_ylabel('z_mm'); ax.set_aspect('equal', adjustable='box')
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0.)
    plt.tight_layout(rect=[0, 0, 0.9, 1])
    
    plt.savefig(OUTPUT_IMAGE_PATH, dpi=300, bbox_inches='tight')
    print(f"Finale Visualisierung abgeschlossen! ✅ Gespeichert unter: {OUTPUT_IMAGE_PATH}")

if __name__ == '__main__':
    visualize_cell_clusters_HYBRID()