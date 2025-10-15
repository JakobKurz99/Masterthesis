import os
import pandas as pd
import numpy as np
import torch
from torch_geometric.data import Data
from scipy.spatial import cKDTree

# Definiere alle möglichen Typen für eine konsistente Kodierung
ALL_NODE_TYPES = sorted([
    'cell', 'anode_tab', 'cathode_tab', 'busbar_plus', 'busbar_minus', 'connector',
    'cooling_plate_top', 'cooling_plate_bottom', 'gapfiller_top', 'gapfiller_bottom',
    'ambient_top', 'ambient_bottom', 'mass_point'
])
ALL_EDGE_TYPES = sorted([
    'inter_cell_conn_x', 'cathode_to_connector', 'connector_to_anode', 'busbar_to_anode',
    'cathode_to_busbar', 'inter_module_busbar', 'inter_layer_z', 'z_conn', 'tab_conn',
    'cp_x_conn', 'cp_z_conn', 'gf_x_conn', 'gf_z_conn', 'amb_x_conn', 'amb_z_conn', 'mass_conn',
    'predicted_conn', 'pooled_conn', 'x_conn', 'diag_conn'
])

def one_hot_encode(series, all_types):
    """ Erstellt eine One-Hot-Kodierung für eine gegebene Serie von Typen. """
    cat_type = pd.CategoricalDtype(categories=all_types, ordered=True)
    series = series.astype(cat_type)
    return torch.tensor(pd.get_dummies(series).values, dtype=torch.float)

def load_graph(path, node_scalers=None, edge_scalers=None):
    dtype_spec = {'cell_idx': str, 'stack_idx': str, 'module_idx': str}
    nodes_df = pd.read_csv(os.path.join(path, "nodes.csv"), dtype=dtype_spec)
    edges_df = pd.read_csv(os.path.join(path, "edges.csv"), dtype=dtype_spec)

    # --- NEU: Erweiterte hierarchische Feature-Erstellung ---
    
    # Helfer-Spalten für GroupBy erstellen
    for col in ['cell_idx', 'stack_idx', 'module_idx']:
        if col in nodes_df.columns:
            nodes_df[f'{col}_numeric'] = pd.to_numeric(nodes_df[col], errors='coerce')

    # 1. Relative Position zur Zelle
    if 'cell_idx_numeric' in nodes_df.columns:
        mean_x = nodes_df.groupby('cell_idx_numeric')['x_mm'].transform('mean')
        mean_z = nodes_df.groupby('cell_idx_numeric')['z_mm'].transform('mean')
        nodes_df['rel_x_mm_cell'] = nodes_df['x_mm'] - mean_x
        nodes_df['rel_z_mm_cell'] = nodes_df['z_mm'] - mean_z
        
    # 2. Relative Position zum Stack
    if 'stack_idx_numeric' in nodes_df.columns:
        mean_x = nodes_df.groupby('stack_idx_numeric')['x_mm'].transform('mean')
        mean_z = nodes_df.groupby('stack_idx_numeric')['z_mm'].transform('mean')
        nodes_df['rel_x_mm_stack'] = nodes_df['x_mm'] - mean_x
        nodes_df['rel_z_mm_stack'] = nodes_df['z_mm'] - mean_z
        
    # 3. Relative Position zum Modul
    if 'module_idx_numeric' in nodes_df.columns:
        mean_x = nodes_df.groupby('module_idx_numeric')['x_mm'].transform('mean')
        mean_z = nodes_df.groupby('module_idx_numeric')['z_mm'].transform('mean')
        nodes_df['rel_x_mm_module'] = nodes_df['x_mm'] - mean_x
        nodes_df['rel_z_mm_module'] = nodes_df['z_mm'] - mean_z
        
    # 4. Relative Position zum gesamten Graphen/Pack
    nodes_df['rel_x_mm_pack'] = nodes_df['x_mm'] - nodes_df['x_mm'].mean()
    nodes_df['rel_z_mm_pack'] = nodes_df['z_mm'] - nodes_df['z_mm'].mean()
    
    # Helfer-Spalten wieder entfernen
    nodes_df.drop(columns=[col for col in nodes_df.columns if '_numeric' in col], inplace=True)

    # --- Feature-Tensor Erstellung ---
    node_type_one_hot = one_hot_encode(nodes_df['type'], ALL_NODE_TYPES)
    
    # NEU: Erweiterte Liste numerischer Features
    cont_node_cols = [
        'x_mm', 'z_mm', 'mass_kg', 'c_th_JK', 
        'rel_x_mm_cell', 'rel_z_mm_cell',
        'rel_x_mm_stack', 'rel_z_mm_stack',
        'rel_x_mm_module', 'rel_z_mm_module',
        'rel_x_mm_pack', 'rel_z_mm_pack'
    ]
    
    valid_cont_node_cols = [col for col in cont_node_cols if col in nodes_df.columns]
    node_features_cont = torch.tensor(nodes_df[valid_cont_node_cols].fillna(0).values, dtype=torch.float)

    # Normalisierung (bleibt gleich, wendet sich aber auf mehr Features an)
    if node_scalers:
        for i, col in enumerate(valid_cont_node_cols):
            if col in node_scalers:
                mean, std = node_scalers[col]['mean'], node_scalers[col]['std']
                node_features_cont[:, i] = (node_features_cont[:, i] - mean) / (std + 1e-6)
    elif node_features_cont.size(0) > 0:
        mean, std = node_features_cont.mean(dim=0, keepdim=True), node_features_cont.std(dim=0, keepdim=True)
        node_features_cont = (node_features_cont - mean) / (std + 1e-6)

    index_cols = ['cell_idx', 'stack_idx', 'module_idx']
    for col in index_cols:
        nodes_df[col] = pd.to_numeric(nodes_df[col], errors='coerce').fillna(0)
    node_features_idx = torch.tensor(nodes_df[[col for col in index_cols if col in nodes_df.columns]].values, dtype=torch.float)
    
    node_features = torch.cat([node_type_one_hot, node_features_cont, node_features_idx], dim=1)
    
    # (Der Rest der Funktion für Edge Features bleibt unverändert)
    edge_type_one_hot = one_hot_encode(edges_df['type'], ALL_EDGE_TYPES)
    cont_edge_cols = ['dx_mm', 'dz_mm', 'length_mm', 'r_th_K_W', 'r_el_Ohm']
    valid_cont_edge_cols = [col for col in cont_edge_cols if col in edges_df.columns]
    edge_features_cont = torch.tensor(edges_df[valid_cont_edge_cols].fillna(0).values, dtype=torch.float)

    if edge_scalers:
        for i, col in enumerate(valid_cont_edge_cols):
            if col in edge_scalers:
                mean, std = edge_scalers[col]['mean'], edge_scalers[col]['std']
                edge_features_cont[:, i] = (edge_features_cont[:, i] - mean) / (std + 1e-6)
    elif edge_features_cont.size(0) > 0:
        mean, std = edge_features_cont.mean(dim=0, keepdim=True), edge_features_cont.std(dim=0, keepdim=True)
        edge_features_cont = (edge_features_cont - mean) / (std + 1e-6)

    edge_attr = torch.cat([edge_type_one_hot, edge_features_cont], dim=1)
    edge_index = torch.tensor(edges_df[['source', 'target']].values, dtype=torch.long).t().contiguous()
    
    data = Data(x=node_features, edge_index=edge_index, edge_attr=edge_attr)
    data.node_types = nodes_df['type'].tolist()
    
    return data, nodes_df, edges_df

def load_graph_pair_for_finetuning(detailed_path, gt_path):
    """
    Erstellt Labels für das Node-Clustering unter Berücksichtigung der
    hierarchischen Struktur (module_idx, stack_idx, cell_idx).
    """
    data, nodes_det, _ = load_graph(detailed_path)
    
    dtype_spec = {'cell_idx': str, 'stack_idx': str, 'module_idx': str}
    nodes_gt = pd.read_csv(os.path.join(gt_path, "nodes.csv"), dtype=dtype_spec)
    
    # Konvertiere Index-Spalten für die Gruppierung
    # Wichtig: Wir behalten sie als Strings, um Mehrdeutigkeiten zu vermeiden
    for col in ['module_idx', 'stack_idx', 'cell_idx']:
        nodes_det[col] = nodes_det[col].astype(str)
        nodes_gt[col] = nodes_gt[col].astype(str)

    cluster_labels = -np.ones(len(nodes_det), dtype=int)

    # --- KORRIGIERTES HIERARCHISCHES LABELING ---
    id_columns = ['module_idx', 'stack_idx', 'cell_idx', 'type']
    
    # Iteriere durch jede einzigartige hierarchische Gruppe im Ground-Truth
    for name, group_gt in nodes_gt.groupby(id_columns):
        
        # Finde die entsprechenden Knoten im detaillierten Graphen
        # Robusterer Filter-Ansatz statt .query()
        group_det = nodes_det[
            (nodes_det['module_idx'] == name[0]) &
            (nodes_det['stack_idx'] == name[1]) &
            (nodes_det['cell_idx'] == name[2]) &
            (nodes_det['type'] == name[3])
        ]

        if group_det.empty or group_gt.empty:
            continue

        # Führe die k-d-Baum-Suche NUR INNERHALB dieser Gruppe durch
        det_coords = group_det[['x_mm', 'z_mm']].values
        gt_coords = group_gt[['x_mm', 'z_mm']].values
        original_gt_indices = group_gt.index.values
        
        kdtree = cKDTree(gt_coords)
        _, nearest_gt_idx_in_subset = kdtree.query(det_coords)
        
        assigned_labels = original_gt_indices[nearest_gt_idx_in_subset]
        cluster_labels[group_det.index] = assigned_labels
    # --- ENDE DER KORREKTUR ---

    data.y = torch.tensor(cluster_labels, dtype=torch.long)
    data.num_clusters = len(nodes_gt)
    data.path = (detailed_path, gt_path)
    data.gt_node_types = nodes_gt['type'].tolist()
    
    return data