import os
import pandas as pd
import numpy as np
import torch
from torch_geometric.data import Data
from scipy.spatial import cKDTree

# <<< NEU START: ANGEPASSTE calculate_ground_truth_features FUNKTION >>>
def calculate_ground_truth_features(nodes_det_df, labels):
    """
    Berechnet die aggregierten Ground-Truth-Features für jeden Cluster.
    Für Cluster vom Typ 'cell' werden die Koordinaten relativ zur Bounding Box
    der Zelle normalisiert. Für alle anderen Typen wird der Mittelwert der
    absoluten Koordinaten verwendet. Masse und Kapazität werden immer summiert.
    """
    nodes_with_labels = nodes_det_df.copy()
    if isinstance(labels, torch.Tensor):
        labels = labels.cpu().numpy()
        
    nodes_with_labels['cluster_id'] = labels

    valid_nodes = nodes_with_labels[nodes_with_labels['cluster_id'] != -1]
    
    # Definiere die Spalten, die am Ende zurückgegeben werden sollen
    feature_order = ['x_mm', 'z_mm', 'mass_kg', 'c_th_JK']

    if valid_nodes.empty:
        return torch.empty((0, len(feature_order)), dtype=torch.float), feature_order

    # 1. Grund-Aggregation für alle durchführen
    aggregation_rules = {
        'x_mm': 'mean',
        'z_mm': 'mean',
        'mass_kg': 'sum',
        'c_th_JK': 'sum',
        'type': 'first', # Um den Typ des Clusters zu bestimmen
        'cell_idx': 'first' # Um die zugehörige Zelle zu finden
    }
    # Sicherstellen, dass die zu aggregierenden Spalten vorhanden sind
    cols_to_agg = {k: v for k, v in aggregation_rules.items() if k in valid_nodes.columns}
    grouped = valid_nodes.groupby('cluster_id').agg(cols_to_agg)

    # 2. Identifiziere die Cluster, die zum Typ 'cell' gehören
    if 'type' in grouped.columns:
        cell_cluster_ids = grouped[grouped['type'] == 'cell'].index
    else:
        cell_cluster_ids = pd.Index([])


    if not cell_cluster_ids.empty and 'cell_idx' in valid_nodes.columns:
        valid_nodes['cell_idx_numeric'] = pd.to_numeric(valid_nodes['cell_idx'], errors='coerce')
        
        # Finde die Bounding Box für jede Zelle im detaillierten Graphen
        cell_bounds = valid_nodes.groupby('cell_idx_numeric').agg(
            cell_min_x=('x_mm', 'min'),
            cell_max_x=('x_mm', 'max'),
            cell_min_z=('z_mm', 'min'),
            cell_max_z=('z_mm', 'max')
        ).reset_index()

        # Ordne jedem Cluster die Bounding Box seiner Zelle zu
        cluster_cell_map = grouped.loc[cell_cluster_ids, ['cell_idx']].copy()
        cluster_cell_map['cell_idx_numeric'] = pd.to_numeric(cluster_cell_map['cell_idx'], errors='coerce')
        cluster_cell_map = pd.merge(cluster_cell_map, cell_bounds, on='cell_idx_numeric', how='left')
        cluster_cell_map.index = cell_cluster_ids # Index wiederherstellen
        
        # Berechne die normalisierten Koordinaten NUR für die Zell-Cluster
        span_x = cluster_cell_map['cell_max_x'] - cluster_cell_map['cell_min_x']
        span_z = cluster_cell_map['cell_max_z'] - cluster_cell_map['cell_min_z']
        span_x[span_x == 0] = 1 # Division durch Null verhindern
        span_z[span_z == 0] = 1

        # Sicherstellen, dass Indizes übereinstimmen
        norm_x = (grouped.loc[cell_cluster_ids, 'x_mm'] - cluster_cell_map['cell_min_x']) / span_x
        norm_z = (grouped.loc[cell_cluster_ids, 'z_mm'] - cluster_cell_map['cell_min_z']) / span_z

        # Überschreibe die Werte in der Haupt-Tabelle
        grouped.loc[cell_cluster_ids, 'x_mm'] = norm_x
        grouped.loc[cell_cluster_ids, 'z_mm'] = norm_z
    
    # 3. Finale Aufbereitung
    sorted_grouped = grouped.sort_index()
    
    # Sicherstellen, dass alle Spalten vorhanden sind und in korrekter Reihenfolge
    for col in feature_order:
        if col not in sorted_grouped:
            sorted_grouped[col] = 0

    return torch.tensor(sorted_grouped[feature_order].values, dtype=torch.float), feature_order
# <<< NEU ENDE: ANGEPASSTE calculate_ground_truth_features FUNKTION >>>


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

    # --- Erweiterte hierarchische Feature-Erstellung ---
    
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

    # <<< NEU START: BOUDNING-BOX NORMALISIERUNG FÜR INPUT FEATURES >>>
    # 5. Normalisierte Koordinaten innerhalb der Zell-Bounding-Box
    if 'cell_idx_numeric' in nodes_df.columns:
        # Finde die Bounding Box für jede einzelne Zelle
        cell_bounds = nodes_df.groupby('cell_idx_numeric').agg(
            cell_min_x=('x_mm', 'min'),
            cell_max_x=('x_mm', 'max'),
            cell_min_z=('z_mm', 'min'),
            cell_max_z=('z_mm', 'max')
        )
        # Füge die Bounding-Box-Info zu jedem Knoten hinzu
        nodes_df = pd.merge(nodes_df, cell_bounds, on='cell_idx_numeric', how='left')

        # Berechne die Ausdehnung der Zelle (vermeide Division durch Null)
        span_x = nodes_df['cell_max_x'] - nodes_df['cell_min_x']
        span_z = nodes_df['cell_max_z'] - nodes_df['cell_min_z']
        span_x[span_x == 0] = 1
        span_z[span_z == 0] = 1

        # Erstelle die normalisierten Koordinaten als neues Feature (Werte von 0 bis 1)
        nodes_df['norm_x_in_cell'] = (nodes_df['x_mm'] - nodes_df['cell_min_x']) / span_x
        nodes_df['norm_z_in_cell'] = (nodes_df['z_mm'] - nodes_df['cell_min_z']) / span_z
        
        # Fülle NaNs für Knoten, die zu keiner Zelle gehören (z.B. Busbars) mit 0
        nodes_df['norm_x_in_cell'] = nodes_df['norm_x_in_cell'].fillna(0)
        nodes_df['norm_z_in_cell'] = nodes_df['norm_z_in_cell'].fillna(0)
    # <<< NEU ENDE: BOUDNING-BOX NORMALISIERUNG FÜR INPUT FEATURES >>>

    # Helfer-Spalten wieder entfernen
    nodes_df.drop(columns=[col for col in nodes_df.columns if '_numeric' in col or '_min_' in col or '_max_' in col or '_span_' in col], inplace=True, errors='ignore')

    # --- Feature-Tensor Erstellung ---
    node_type_one_hot = one_hot_encode(nodes_df['type'], ALL_NODE_TYPES)
    
    # Erweiterte Liste numerischer Features
    cont_node_cols = [
        'x_mm', 'z_mm', 'mass_kg', 'c_th_JK', 
        'rel_x_mm_cell', 'rel_z_mm_cell',
        'rel_x_mm_stack', 'rel_z_mm_stack',
        'rel_x_mm_module', 'rel_z_mm_module',
        'rel_x_mm_pack', 'rel_z_mm_pack',
        'norm_x_in_cell', 'norm_z_in_cell' # <-- HIER DIE NEUEN FEATURES
    ]
    
    valid_cont_node_cols = [col for col in cont_node_cols if col in nodes_df.columns]
    node_features_cont = torch.tensor(nodes_df[valid_cont_node_cols].fillna(0).values, dtype=torch.float)

    # Normalisierung (bleibt gleich)
    if node_scalers:
        for i, col in enumerate(valid_cont_node_cols):
            if col in node_scalers:
                mean, std = node_scalers[col]['mean'], node_scalers[col]['std']
                node_features_cont[:, i] = (node_features_cont[:, i] - mean) / (std + 1e-6)
    elif node_features_cont.size(0) > 0:
        mean, std = node_features_cont.mean(dim=0, keepdim=True), node_features_cont.std(dim=0, keepdim=True)
        node_features_cont = (node_features_cont - mean) / (std + 1e-6)

    index_cols_for_features = ['cell_idx', 'stack_idx', 'module_idx']
    idx_feature_list = []
    for col in index_cols_for_features:
        if col in nodes_df.columns:
            numeric_col = pd.to_numeric(nodes_df[col], errors='coerce').fillna(0).values
            idx_feature_list.append(torch.tensor(numeric_col, dtype=torch.float).view(-1, 1))

    if idx_feature_list:
        node_features_idx = torch.cat(idx_feature_list, dim=1)
        node_features = torch.cat([node_type_one_hot, node_features_cont, node_features_idx], dim=1)
    else:
        node_features = torch.cat([node_type_one_hot, node_features_cont], dim=1)
    
    # (Rest der Funktion für Edge Features bleibt unverändert)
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

# Die load_graph_pair_for_finetuning Funktion ist jetzt nicht mehr nötig, da die Label-Erstellung
# direkt im finetune.py Skript durch die create_labels Funktion gehandhabt wird,
# die wir nicht ändern müssen. Man könnte sie zur Vereinfachung entfernen oder stehen lassen.
def load_graph_pair_for_finetuning(detailed_path, gt_path):
    data, nodes_det, _ = load_graph(detailed_path)
    # ... der Rest dieser Funktion wird durch create_labels in finetune.py abgedeckt
    # und ist daher nicht mehr primär relevant.
    return data