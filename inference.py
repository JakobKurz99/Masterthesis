import torch
import pandas as pd
import numpy as np
import os
from sklearn.cluster import KMeans
from tqdm import tqdm

# Importiere deine Original-Skripte, um auf die GT-Logik und Konstanten zuzugreifen
from gnn_model import GraphSimplifierGNN
from data_loader import load_graph 
from config import * # Importiert alle Konstanten wie CELL_LENGTH_X_MM etc.

# +++ UNVERÄNDERTE FUNKTION ZUR EIGENSCHAFTSBERECHNUNG +++
def _cluster_and_create_supernodes(nodes_to_process, all_embeddings, rules_dict, context=None):
    supernodes = []
    if nodes_to_process.empty: return pd.DataFrame(supernodes)
    if context is None: context = {}
    for node_type, group_det in nodes_to_process.groupby('type'):
        num_clusters = rules_dict.get(node_type, 0)
        if num_clusters == 0 or len(group_det) < num_clusters: continue
        total_mass_component = group_det['mass_kg'].sum()
        total_c_th_component = group_det.get('c_th_JK', 0).sum()
        mass_per_supernode = total_mass_component / num_clusters if num_clusters > 0 else 0
        c_th_per_supernode = total_c_th_component / num_clusters if num_clusters > 0 else 0
        embeddings_det_group = all_embeddings[group_det.index.values]
        local_labels = KMeans(n_clusters=num_clusters, random_state=42, n_init='auto').fit_predict(embeddings_det_group) if num_clusters > 1 else np.zeros(len(group_det), dtype=int)
        for i in range(num_clusters):
            nodes_in_cluster = group_det.iloc[local_labels == i]
            if len(nodes_in_cluster) == 0: continue
            x_pos, z_pos = nodes_in_cluster['x_mm'].mean(), nodes_in_cluster['z_mm'].mean()
            supernodes.append({'type': node_type, 'x_mm': x_pos, 'z_mm': z_pos,
                               'mass_kg': mass_per_supernode, 'c_th_JK': c_th_per_supernode, 
                               'cell_idx': context.get('cell_id'), 'stack_idx': context.get('stack_id'),
                               'module_idx': context.get('module_id')})
    return pd.DataFrame(supernodes)

# +++ FINALE, UMFASSENDE FUNKTION, DIE DIE GESAMTE GT-GEOMETRIE ANWENDET +++
def _apply_full_ground_truth_geometry(supernodes_df, gap_mm_cell, gap_mm_stack, gap_mm_module):
    print("\nWende komplettes Ground-Truth-Geometrie-Template an...")
    corrected_df = supernodes_df.copy()

    for col in ['module_idx', 'stack_idx', 'cell_idx']:
        if col in corrected_df.columns:
            corrected_df[col] = pd.to_numeric(corrected_df[col], errors='coerce').fillna(-1).astype(int)

    cell_template_coords = {
        'cell': [{'x': x, 'z': z} for z in GT_CELL_NODE_Z_OFFSETS for x in GT_CELL_NODE_OFFSETS],
        'anode_tab': [{'x': -X_TAB_LENGTH_MM / 2, 'z': CELL_WIDTH_Z_MM / 2}],
        'cathode_tab': [{'x': CELL_LENGTH_X_MM + X_TAB_LENGTH_MM / 2, 'z': CELL_WIDTH_Z_MM / 2}],
        'gapfiller_top': [{'x': CELL_LENGTH_X_MM / 2, 'z': CELL_WIDTH_Z_MM + Z_GAPFILLER_OFFSET_MM}],
        'gapfiller_bottom': [{'x': CELL_LENGTH_X_MM / 2, 'z': -Z_GAPFILLER_OFFSET_MM}]
    }

    last_x_max_component = 0.0
    last_ids = {'module': 0, 'stack': 0}
    
    unique_cells = corrected_df[corrected_df['cell_idx'] > 0][['module_idx', 'stack_idx', 'cell_idx']].drop_duplicates().sort_values(by=['module_idx', 'stack_idx', 'cell_idx']).values

    for module_id, stack_id, cell_id in unique_cells:
        if module_id > last_ids['module']:
            x_offset = last_x_max_component + gap_mm_module if last_ids['module'] != 0 else 0
            last_ids = {'module': module_id, 'stack': stack_id}
        elif stack_id > last_ids['stack']:
            x_offset = last_x_max_component + gap_mm_stack
            last_ids.update({'stack': stack_id})
        else:
            x_offset = last_x_max_component + gap_mm_cell

        for node_type, coords_list in cell_template_coords.items():
            mask = (corrected_df['module_idx'] == module_id) & (corrected_df['stack_idx'] == stack_id) & (corrected_df['cell_idx'] == cell_id) & (corrected_df['type'] == node_type)
            nodes_to_update = corrected_df[mask]
            if not nodes_to_update.empty and len(nodes_to_update) == len(coords_list):
                nodes_to_update = nodes_to_update.sort_values(by=['z_mm', 'x_mm'])
                coords_list.sort(key=lambda c: (c['z'], c['x']))
                new_x = [c['x'] + x_offset for c in coords_list]
                new_z = [c['z'] for c in coords_list]
                corrected_df.loc[nodes_to_update.index, ['x_mm', 'z_mm']] = np.array([new_x, new_z]).T
        
        last_x_max_component = (CELL_LENGTH_X_MM + X_TAB_LENGTH_MM) + x_offset

    for module_id in corrected_df[corrected_df['module_idx'] > 0]['module_idx'].unique():
        # Busbars pro Modul
        busbar_plus = corrected_df[(corrected_df['module_idx'] == module_id) & (corrected_df['type'] == 'busbar_plus')]
        if not busbar_plus.empty:
            first_anode = corrected_df[(corrected_df['module_idx'] == module_id) & (corrected_df['stack_idx'] == 1) & (corrected_df['cell_idx'] == 1) & (corrected_df['type'] == 'anode_tab')]
            if not first_anode.empty:
                busbar_x = first_anode['x_mm'].iloc[0] - 50
                corrected_df.loc[busbar_plus.index, 'x_mm'] = busbar_x
                corrected_df.loc[busbar_plus.index, 'z_mm'] = first_anode['z_mm'].iloc[0]

        busbar_minus = corrected_df[(corrected_df['module_idx'] == module_id) & (corrected_df['type'] == 'busbar_minus')]
        if not busbar_minus.empty:
            last_stack_idx = corrected_df[corrected_df['module_idx'] == module_id]['stack_idx'].max()
            last_cell_idx = corrected_df[(corrected_df['module_idx'] == module_id) & (corrected_df['stack_idx'] == last_stack_idx)]['cell_idx'].max()
            last_cathode = corrected_df[(corrected_df['module_idx'] == module_id) & (corrected_df['stack_idx'] == last_stack_idx) & (corrected_df['cell_idx'] == last_cell_idx) & (corrected_df['type'] == 'cathode_tab')]
            if not last_cathode.empty:
                busbar_x = last_cathode['x_mm'].iloc[0] + 50
                corrected_df.loc[busbar_minus.index, 'x_mm'] = busbar_x
                corrected_df.loc[busbar_minus.index, 'z_mm'] = last_cathode['z_mm'].iloc[0]

        # +++ KORRIGIERTE LOGIK FÜR STACK CONNECTORS +++
        # 1. Finde alle Verbinder im Modul und sortiere sie nach ihrer ungefähren x-Position.
        #    Dies gibt uns eine verlässliche Reihenfolge (Verbinder für Lücke 1, Lücke 2, etc.).
        stack_connectors = corrected_df[
            (corrected_df['module_idx'] == module_id) & (corrected_df['type'] == 'stack_connector')
        ].sort_values(by='x_mm')

        # 2. Iteriere durch die sortierten Verbinder und weise sie der korrekten Lücke zu.
        for i, (connector_index, _) in enumerate(stack_connectors.iterrows()):
            # Der i-te Verbinder (0-indiziert) gehört in die Lücke zwischen Stack i+1 und i+2.
            prev_stack_id = i + 1
            next_stack_id = i + 2

            # Finde die letzte Zelle des vorherigen Stacks.
            last_cell_in_prev_stack = corrected_df[
                (corrected_df['module_idx'] == module_id) & (corrected_df['stack_idx'] == prev_stack_id)
            ]['cell_idx'].max()

            # Finde die exakte Kathode und Anode, die diese Lücke definieren.
            cathode = corrected_df[
                (corrected_df['module_idx'] == module_id) &
                (corrected_df['stack_idx'] == prev_stack_id) &
                (corrected_df['cell_idx'] == last_cell_in_prev_stack) &
                (corrected_df['type'] == 'cathode_tab')
            ]
            anode = corrected_df[
                (corrected_df['module_idx'] == module_id) &
                (corrected_df['stack_idx'] == next_stack_id) &
                (corrected_df['cell_idx'] == 1) &  # Die erste Zelle des nächsten Stacks
                (corrected_df['type'] == 'anode_tab')
            ]
            
            # 3. Berechne den exakten Mittelpunkt und weise ihn zu.
            if not cathode.empty and not anode.empty:
                connector_x = (cathode['x_mm'].iloc[0] + anode['x_mm'].iloc[0]) / 2
                connector_z = cathode['z_mm'].iloc[0] # z-Position ist identisch
                corrected_df.loc[connector_index, ['x_mm', 'z_mm']] = [connector_x, connector_z]

    print("Positionskorrektur nach Ground-Truth-Template abgeschlossen.")
    return corrected_df

def simplify_nodes_only():
    print("Starte Inferenz-Prozess...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    GNN_MODEL_PATH = './gnn_finetuned_pack_final.pth'
    NEW_DETAILED_GRAPH_PATH = './PMM_Input_Detailed_Battery'
    PACK_GT_REF_PATH = './PMM_Output_GT_Pack'
    OUTPUT_PATH = './PMM_Simplified_Output_Nodes'
    
    CELL_SPECIFIC_RULES = {'cell': 9, 'anode_tab': 1, 'cathode_tab': 1, 'gapfiller_top': 1, 'gapfiller_bottom': 1}
    MODULE_SPECIFIC_RULES = {'busbar_plus': 1, 'busbar_minus': 1, 'stack_connector': 3}
    PACK_SHARED_TYPES = ['cooling_plate_top', 'cooling_plate_bottom', 'ambient_top', 'ambient_bottom']
    
    data_det, nodes_det_df, _ = load_graph(NEW_DETAILED_GRAPH_PATH)
    data_det = data_det.to(device)
    _, nodes_pack_rules_df, _ = load_graph(PACK_GT_REF_PATH)
    gnn_model = GraphSimplifierGNN(node_feature_dim=data_det.x.shape[1], edge_feature_dim=data_det.edge_attr.shape[1], hidden_channels=384, num_layers=4, embedding_dim=384).to(device)
    gnn_model.load_state_dict(torch.load(GNN_MODEL_PATH, map_location=device, weights_only=True))
    gnn_model.eval()
    
    print("Berechne Embeddings...")
    with torch.no_grad():
        all_detailed_node_embeddings = gnn_model(data_det.x, data_det.edge_index, data_det.edge_attr).cpu().numpy()
        
    print("\nBeginne hierarchische Verarbeitung...")
    all_supernodes_list = []
    if 'stack_idx' not in nodes_det_df.columns: nodes_det_df['stack_idx'] = 0
    
    # 1. Zell-spezifische Knoten
    cell_types = list(CELL_SPECIFIC_RULES.keys())
    cell_nodes_df = nodes_det_df[nodes_det_df['type'].isin(cell_types)].copy()
    unique_cells = cell_nodes_df[['module_idx', 'stack_idx', 'cell_idx']].dropna().drop_duplicates().values
    print(f"Verarbeite {len(unique_cells)} Zellen-Instanzen...")
    for module_id, stack_id, cell_id in tqdm(unique_cells, desc="Zellen"):
        nodes = cell_nodes_df[(cell_nodes_df['module_idx'] == module_id) & (cell_nodes_df['stack_idx'] == stack_id) & (cell_nodes_df['cell_idx'] == cell_id)]
        if nodes.empty: continue
        all_supernodes_list.append(_cluster_and_create_supernodes(nodes, all_detailed_node_embeddings, CELL_SPECIFIC_RULES, {'module_id': module_id, 'stack_id': stack_id, 'cell_id': cell_id}))

    # 2. Modul-spezifische Knoten (Busbars)
    module_types = list(MODULE_SPECIFIC_RULES.keys())
    module_nodes_df = nodes_det_df[nodes_det_df['type'].isin(module_types)].copy()
    unique_modules = module_nodes_df['module_idx'].dropna().unique()
    for module_id in unique_modules:
        nodes = module_nodes_df[module_nodes_df['module_idx'] == module_id]
        all_supernodes_list.append(_cluster_and_create_supernodes(nodes, all_detailed_node_embeddings, MODULE_SPECIFIC_RULES, {'module_id': module_id, 'stack_idx': -1, 'cell_idx': -1}))

    # 3. Stack-Connectors
    sc_nodes_df = nodes_det_df[nodes_det_df['type'] == 'stack_connector'].copy()
    for module_id in sc_nodes_df['module_idx'].dropna().unique():
        nodes_in_module = sc_nodes_df[sc_nodes_df['module_idx'] == module_id]
        num_stacks = len(nodes_det_df[nodes_det_df['module_idx'] == module_id]['stack_idx'].unique())
        rules = {'stack_connector': num_stacks - 1} if num_stacks > 1 else {}
        if not rules: continue
        all_supernodes_list.append(_cluster_and_create_supernodes(nodes_in_module, all_detailed_node_embeddings, rules, {'module_id': module_id, 'stack_idx': -1, 'cell_idx': -1}))

    # 4. Pack-übergreifende Knoten
    print(f"Verarbeite {len(PACK_SHARED_TYPES)} Pack-Level Komponenten...")
    shared_nodes_df = nodes_det_df[nodes_det_df['type'].isin(PACK_SHARED_TYPES)]
    pack_target_counts = nodes_pack_rules_df['type'].value_counts().to_dict()
    all_supernodes_list.append(_cluster_and_create_supernodes(shared_nodes_df, all_detailed_node_embeddings, pack_target_counts))
    
    approximated_supernodes_df = pd.concat(all_supernodes_list, ignore_index=True)
    
    final_nodes_df = _apply_full_ground_truth_geometry(
        approximated_supernodes_df, 
        gap_mm_cell=0.45, 
        gap_mm_stack=36.75, 
        gap_mm_module=136.75
    )
    
    if not final_nodes_df.empty:
        # Finale Sortierung und ID-Erstellung
        if 'id' in final_nodes_df.columns:
            final_nodes_df = final_nodes_df.drop(columns=['id'])
        final_nodes_df = final_nodes_df.sort_values(by=['module_idx', 'stack_idx', 'cell_idx', 'x_mm', 'z_mm']).reset_index(drop=True)
        final_nodes_df.insert(0, 'id', final_nodes_df.index)
        
        for col in ['module_idx', 'stack_idx', 'cell_idx']:
            if col in final_nodes_df.columns:
                final_nodes_df[col] = pd.to_numeric(final_nodes_df[col], errors='coerce').fillna(-1).astype(int)
        
        cols_order = ['id', 'type', 'x_mm', 'z_mm', 'mass_kg', 'c_th_JK', 'cell_idx', 'stack_idx', 'module_idx']
        final_cols = [col for col in cols_order if col in final_nodes_df.columns]
        final_nodes_df = final_nodes_df[final_cols]

    print(f"\n{len(final_nodes_df)} Superknoten erfolgreich erstellt und positioniert.")
    if not os.path.exists(OUTPUT_PATH): os.makedirs(OUTPUT_PATH)
    nodes_output_path = os.path.join(OUTPUT_PATH, 'nodes.csv')
    final_nodes_df.to_csv(nodes_output_path, index=False)
    
    print(f"\nInferenz abgeschlossen! ✅")
    print(f"Die neue nodes.csv wurde hier gespeichert: {OUTPUT_PATH}")

if __name__ == '__main__':
    simplify_nodes_only()