# main.py

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from config import *
from battery_model import DetailedPMMCell, GroundTruthPMMCell, PMMStack, PMMModule, PMMNode, PMMEdge, PMMBatteryPack

# =========================================
# HILFSFUNKTIONEN (EXPORT & PLOT)
# =========================================
def normalize_coordinates(nodes_df, model_type):
    """
    Verschiebt alle Knoten an den universellen Ursprung.
    """
    if nodes_df.empty:
        return nodes_df

    z_shift = Z_AMBIENT_OFFSET_MM
    nodes_df['z_mm'] += z_shift

    # --- KORREKTUR: Robuste Suche nach dem ersten Anoden-Tab ---
    # 1. Schließe alle "Sonderknoten" (wie zentrale Kühler) aus, die keinen echten Zellbezug haben.
    # Wir betrachten nur noch Knoten, die zu einer Zelle (cell_idx > 0) gehören.
    cell_components_df = nodes_df[nodes_df['cell_idx'] > 0].copy()

    if cell_components_df.empty:
        # Fallback, falls es überhaupt keine echten Zellen gibt (sollte nie passieren)
        first_anode_tabs = pd.DataFrame()
    else:
        # 2. Führe die Suche nach den minimalen Indizes auf diesem sauberen DataFrame durch.
        # Das garantiert, dass wir stack_idx=1 und cell_idx=1 finden.
        min_module_idx = cell_components_df['module_idx'].min()
        min_stack_idx = cell_components_df[cell_components_df['module_idx'] == min_module_idx]['stack_idx'].min()
        min_cell_idx = cell_components_df[(cell_components_df['module_idx'] == min_module_idx) & (cell_components_df['stack_idx'] == min_stack_idx)]['cell_idx'].min()

        # 3. Wende den finalen, nun korrekten Filter an.
        first_anode_tabs = cell_components_df[
            (cell_components_df['type'] == 'anode_tab') &
            (cell_components_df['module_idx'] == min_module_idx) &
            (cell_components_df['stack_idx'] == min_stack_idx) &
            (cell_components_df['cell_idx'] == min_cell_idx)
        ]
    # --- ENDE DER KORREKTUR ---
    
    anode_x_for_norm = first_anode_tabs['x_mm'].mean()
    print(f"DEBUG ({model_type}): Anoden-Tab-X für Normalisierung gefunden bei: {anode_x_for_norm:.4f}")

    if first_anode_tabs.empty:
        # Dieser Fallback wird jetzt nur noch im echten Fehlerfall genutzt.
        x_shift = -nodes_df['x_mm'].min()
    else:
        first_anode_center_x = first_anode_tabs['x_mm'].mean()
        hypothetical_busbar_x = first_anode_center_x - 50.0
        x_shift = -hypothetical_busbar_x

    nodes_df['x_mm'] += x_shift
    
    print(f"Koordinaten für '{model_type}' normalisiert: Verschiebung um ({x_shift:.2f}, {z_shift:.2f}) mm.")
    return nodes_df

def export_data(df_nodes, df_edges, output_dir):
    """Speichert Knoten- und Kanten-DataFrames als CSV-Dateien."""
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    nodes_path = os.path.join(output_dir, "nodes.csv")
    edges_path = os.path.join(output_dir, "edges.csv")
    df_nodes.to_csv(nodes_path, index=False)
    df_edges.to_csv(edges_path, index=False)
    print(f"Daten erfolgreich exportiert nach: {output_dir}")

def plot_graph(df_nodes, df_edges, filename, output_dir):
    """Visualisiert den Graphen basierend auf den Knotentypen."""
    fig, ax = plt.subplots(figsize=(18, 8))
    ax.set_aspect('equal', adjustable='box')

    edge_colors = {
        'x_conn': 'lightblue', 'z_conn': 'steelblue', 'diag_conn': 'dodgerblue',
        'tab_conn': 'grey', 'inter_cell_conn_x': 'black', 'inter_cell_conn_diag': 'darkgrey',
        'anode_conn': 'red', 'cathode_conn': 'blue', 'inter_layer_z': 'purple',
        'inter_cooling_plate_top_x': 'cyan', 'inter_ambient_top_x': 'orchid',
        'inter_cooling_plate_bottom_x': 'cyan', 'inter_ambient_bottom_x': 'orchid',
        'inter_cooling_plate_top_diag': 'darkcyan', 'inter_ambient_top_diag': 'darkorchid',
        'inter_cooling_plate_bottom_diag': 'darkcyan', 'inter_ambient_bottom_diag': 'darkorchid',
    }

    for _, edge in df_edges.iterrows():
        try:
            source_node = df_nodes[df_nodes['id'] == edge['source']].iloc[0]
            target_node = df_nodes[df_nodes['id'] == edge['target']].iloc[0]
            ax.plot([source_node['x_mm'], target_node['x_mm']], [source_node['z_mm'], target_node['z_mm']],
                    color=edge_colors.get(edge['type'], 'lightgrey'),
                    linestyle='-', linewidth=0.7, alpha=0.6, zorder=1)
        except (KeyError, IndexError):
            continue

    type_colors = {
        'cell': 'black', 'anode_tab': 'red', 'cathode_tab': 'blue',
        'gapfiller_top': 'green', 'gapfiller_bottom': 'green',
        'cooling_plate_top': 'cyan', 'cooling_plate_bottom': 'cyan',
        'ambient_top': 'purple', 'ambient_bottom': 'purple'
    }
    for node_type, color in type_colors.items():
        subset = df_nodes[df_nodes['type'] == node_type]
        ax.scatter(subset['x_mm'], subset['z_mm'], s=20, color=color, label=node_type, zorder=5)

    ax.set_xlabel('X-Richtung [mm]')
    ax.set_ylabel('Z-Richtung [mm]')
    ax.set_title('Visualisierung des PMM-Modells')
    # Vermeide doppelte Legenden-Einträge
    handles, labels = plt.gca().get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), loc='upper left', bbox_to_anchor=(1.01, 1.0))
    plt.grid(True, linestyle=':', alpha=0.6)

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    full_path = os.path.join(output_dir, filename)
    plt.savefig(full_path, dpi=300, bbox_inches='tight')
    print(f"Grafik gespeichert: {full_path}")
    plt.close()

def ensure_final_structure(nodes_df, edges_df):
    """ Stellt die korrekte Spaltenreihenfolge sicher und füllt fehlende Werte. """
    # KORREKTUR: 'stack_idx' zu den finalen Spalten hinzugefügt
    final_node_columns = ['id', 'type', 'x_mm', 'z_mm', 'mass_kg', 'c_th_JK', 'cell_idx', 'stack_idx', 'module_idx']
    final_edge_columns = ['source', 'target', 'type', 'r_th_K_W', 'r_el_Ohm', 'source_type', 'target_type', 'dx_mm', 'dz_mm', 'length_mm', 'cell_idx', 'stack_idx', 'module_idx']
    
    # (Rest der Funktion bleibt unverändert)
    for col in final_node_columns:
        if col not in nodes_df.columns: nodes_df[col] = np.nan
    for col in final_edge_columns:
        if col not in edges_df.columns: edges_df[col] = np.nan
    
    if edges_df['source_type'].isnull().any():
        node_dict = nodes_df.set_index('id').to_dict('index')
        edges_df['source_type'] = edges_df['source'].map(lambda x: node_dict.get(x, {}).get('type'))
        edges_df['target_type'] = edges_df['target'].map(lambda x: node_dict.get(x, {}).get('type'))
        source_coords = edges_df['source'].map(lambda x: node_dict.get(x, {'x_mm': np.nan, 'z_mm': np.nan}))
        target_coords = edges_df['target'].map(lambda x: node_dict.get(x, {'x_mm': np.nan, 'z_mm': np.nan}))
        edges_df['dx_mm'] = [t['x_mm'] - s['x_mm'] for s, t in zip(source_coords, target_coords)]
        edges_df['dz_mm'] = [t['z_mm'] - s['z_mm'] for s, t in zip(source_coords, target_coords)]
        edges_df['length_mm'] = np.sqrt(edges_df['dx_mm']**2 + edges_df['dz_mm']**2)
        
    return nodes_df[final_node_columns], edges_df[final_edge_columns]

# =========================================
# ANWENDUNGSFUNKTIONEN
# =========================================
def create_detailed_cell_and_export(module_idx=1):
    print("--- Erstelle detaillierte Einzelzelle ---")
    cell = DetailedPMMCell(cell_idx=1, stack_idx=1, module_idx=module_idx)
    cell.create_nodes(); cell.create_edges()
    cell.df_nodes = normalize_coordinates(cell.df_nodes, "cell")
    nodes, edges = ensure_final_structure(cell.df_nodes, cell.df_edges)
    export_data(nodes, edges, output_dir="PMM_Input_Detailed_Cell")
    print("Detaillierte Einzelzelle erfolgreich exportiert.\n")

def create_detailed_stack_and_export(num_cells=8, gap_mm=0.45, module_idx=1):
    print(f"--- Erstelle detaillierten Stack mit {num_cells} Zellen ---")
    
    # +++ KORREKTUR: Nutze die PMMStack-Klasse, um Duplizierung zu vermeiden +++
    # 1. Erstelle eine Liste von Zellen, genau wie in der Modul-Funktion
    cell_list = [DetailedPMMCell(cell_idx=i+1, stack_idx=1, module_idx=module_idx) for i in range(num_cells)]
    for cell in cell_list: 
        cell.create_nodes()
        cell.create_edges()
    
    # 2. Delegiere den Zusammenbau an die PMMStack-Klasse
    stack = PMMStack(cells=cell_list, gap_mm=gap_mm)
    stack.build()
    
    # 3. Normalisiere und exportiere das Ergebnis
    stack.combined_nodes = normalize_coordinates(stack.combined_nodes, "stack")
    nodes, edges = ensure_final_structure(stack.combined_nodes, stack.combined_edges)
    export_data(nodes, edges, "PMM_Input_Detailed_Stack")
    print("Detaillierter Stack erfolgreich exportiert.\n")
    # +++ ENDE DER KORREKTUR +++

def create_ground_truth_cell_and_export(module_idx=1):
    print("--- Erstelle GT Einzelzelle ---")
    cell = GroundTruthPMMCell(cell_idx=1, stack_idx=1, module_idx=module_idx, standalone=True)
    cell.create_nodes(); cell.create_edges()
    cell.df_nodes = normalize_coordinates(cell.df_nodes, "cell")
    nodes, edges = ensure_final_structure(cell.df_nodes, cell.df_edges)
    export_data(nodes, edges, "PMM_Output_GT_Cell")
    print(f"Anzahl Knoten (GT Cell): {len(nodes)}")
    print(f"Anzahl Kanten (GT Cell): {len(edges)}")
    plot_graph(nodes, edges, "gt_cell.png", "PMM_Output_GT_Cell")
    print("GT-Zelle erfolgreich exportiert.\n")

def create_ground_truth_stack_and_export(num_cells=8, gap_mm_cell=0.45, module_idx=1):
    print(f"--- Erstelle GT Stack mit {num_cells} Zellen ---")
    
    # Verwende die letzte saubere Implementierung
    cell_data_list = []
    for i in range(num_cells):
        cell = GroundTruthPMMCell(cell_idx=i + 1, stack_idx=1, module_idx=module_idx, standalone=False)
        cell.create_nodes()
        cell.create_edges()
        cell_data_list.append({'nodes': cell.df_nodes, 'edges': cell.df_edges})

    combined_nodes = cell_data_list[0]['nodes'].copy()
    combined_edges = cell_data_list[0]['edges'].copy()
    
    # +++ DEBUGGING +++
    # Position des ersten Anoden-Tabs, nachdem die erste Zelle hinzugefügt wurde.
    anode_x_after_first_cell = combined_nodes[(combined_nodes['type'] == 'anode_tab') & (combined_nodes['cell_idx'] == 1)]['x_mm'].mean()
    print(f"DEBUG (Stack): Anoden-Tab-X (cell_idx=1) nach Initialisierung: {anode_x_after_first_cell:.4f}")
    # +++ ENDE DEBUGGING +++

    for i in range(1, num_cells):
        nodes_to_add = cell_data_list[i]['nodes'].copy()
        edges_to_add = cell_data_list[i]['edges'].copy()

        id_offset = combined_nodes['id'].max() + 1
        x_offset = combined_nodes['x_mm'].max() + gap_mm_cell - nodes_to_add['x_mm'].min()
        
        # +++ DEBUGGING +++
        if i == 1: # Nur für die erste Iteration ausgeben, um es übersichtlich zu halten
            print(f"DEBUG (Stack): Iteration i=1, berechneter x_offset: {x_offset:.4f}")
        # +++ ENDE DEBUGGING +++

        nodes_to_add['x_mm'] += x_offset
        nodes_to_add['id'] += id_offset
        edges_to_add['source'] += id_offset
        edges_to_add['target'] += id_offset

        prev_cathode_id = combined_nodes[(combined_nodes['type'] == 'cathode_tab') & (combined_nodes['cell_idx'] == i)]['id'].iloc[0]
        current_anode_id = nodes_to_add[nodes_to_add['type'] == 'anode_tab']['id'].iloc[0]
        inter_cell_edge = pd.DataFrame([PMMEdge(prev_cathode_id, current_anode_id, 0, 0, 'inter_cell_conn_x', (i, i + 1), 1, module_idx).to_dict()])

        combined_nodes = pd.concat([combined_nodes, nodes_to_add], ignore_index=True)
        combined_edges = pd.concat([combined_edges, edges_to_add, inter_cell_edge], ignore_index=True)

    stack_nodes = combined_nodes
    stack_edges = combined_edges
    
    # Füge die gemeinsamen Kühlungs- und Ambient-Knoten hinzu
    current_id = stack_nodes['id'].max() + 1
    cell_and_tab_nodes = stack_nodes[stack_nodes['type'].isin(['cell', 'anode_tab', 'cathode_tab'])]
    midpoint_x = (cell_and_tab_nodes['x_mm'].min() + cell_and_tab_nodes['x_mm'].max()) / 2
    central_nodes_data = [('cooling_plate_top', CELL_WIDTH_Z_MM + Z_COOLING_PLATE_OFFSET_MM), ('cooling_plate_bottom', -Z_COOLING_PLATE_OFFSET_MM), ('ambient_top', CELL_WIDTH_Z_MM + Z_AMBIENT_OFFSET_MM), ('ambient_bottom', -Z_AMBIENT_OFFSET_MM)]
    central_nodes = [PMMNode(current_id + i, name, midpoint_x, z, 0, 0, 0, 0, module_idx).to_dict() for i, (name, z) in enumerate(central_nodes_data)]
    central_ids = {n['type']: n['id'] for n in central_nodes}
    stack_nodes = pd.concat([stack_nodes, pd.DataFrame(central_nodes)], ignore_index=True)
    central_edges = []
    for _, row in stack_nodes[stack_nodes['type'] == 'gapfiller_top'].iterrows():
        central_edges.append(PMMEdge(int(row['id']), central_ids['cooling_plate_top'], 0, 0, 'inter_layer_z', 0, 0, module_idx).to_dict())
    for _, row in stack_nodes[stack_nodes['type'] == 'gapfiller_bottom'].iterrows():
        central_edges.append(PMMEdge(int(row['id']), central_ids['cooling_plate_bottom'], 0, 0, 'inter_layer_z', 0, 0, module_idx).to_dict())
    central_edges.append(PMMEdge(central_ids['cooling_plate_top'], central_ids['ambient_top'], 0, 0, 'z_conn', 0, 0, module_idx).to_dict())
    central_edges.append(PMMEdge(central_ids['cooling_plate_bottom'], central_ids['ambient_bottom'], 0, 0, 'z_conn', 0, 0, module_idx).to_dict())
    stack_edges = pd.concat([stack_edges, pd.DataFrame(central_edges)], ignore_index=True)

    # +++ DEBUGGING +++
    # Wir schauen uns die Koordinate AN, BEVOR sie in die Normalisierung geht.
    anode_x_before_norm = stack_nodes[(stack_nodes['type'] == 'anode_tab') & (stack_nodes['cell_idx'] == 1)]['x_mm'].mean()
    print(f"DEBUG (Stack): Anoden-Tab-X (cell_idx=1) VOR Normalisierung: {anode_x_before_norm:.4f}")
    # +++ ENDE DEBUGGING +++

    stack_nodes = normalize_coordinates(stack_nodes, "stack")
    nodes, edges = ensure_final_structure(stack_nodes, stack_edges)
    export_data(nodes, edges, "PMM_Output_GT_Stack")
    print(f"Anzahl Knoten (GT Stack): {len(nodes)}")
    print(f"Anzahl Kanten (GT Stack): {len(edges)}")
    print("GT-Stack erfolgreich exportiert.\n")

def create_module_and_export(num_stacks=4, cells_per_stack=8, stack_gap_mm=36.75, module_idx=1):
    print(f"--- Erstelle detailliertes Modul {module_idx} ---")
    all_stacks = []
    for i in range(num_stacks):
        cell_list = [DetailedPMMCell(cell_idx=j+1, stack_idx=i+1, module_idx=module_idx) for j in range(cells_per_stack)]
        for cell in cell_list: cell.create_nodes(); cell.create_edges()
        stack = PMMStack(cells=cell_list, gap_mm=0.45); stack.build()
        all_stacks.append(stack)
    module = PMMModule(stacks=all_stacks, gap_mm_stack=stack_gap_mm, module_idx=module_idx); module.build()
    module.nodes = normalize_coordinates(module.nodes, "module")
    nodes, edges = ensure_final_structure(module.nodes, module.edges)
    export_data(nodes, edges, "PMM_Input_Detailed_Module")
    print("Modul erfolgreich exportiert.\n")

def create_ground_truth_module_and_export(num_stacks=4, cells_per_stack=8, gap_mm_cell=13.7, gap_mm_stack=50.0, module_idx=1):
    """ Erstellt ein komplettes Ground-Truth-Modul mit zentralen Kühlkomponenten. """
    print(f"--- Erstelle Ground-Truth Modul mit {num_stacks} Stacks ---")

    all_nodes_list = []
    all_edges_list = []
    
    last_x_max = 0
    for i in range(num_stacks):
        stack_idx = i + 1
        for j in range(cells_per_stack):
            cell_idx = j + 1
            
            cell = GroundTruthPMMCell(cell_idx=cell_idx, stack_idx=stack_idx, module_idx=module_idx, standalone=False)
            cell.create_nodes()
            cell.create_edges()
            nodes, edges = cell.df_nodes.copy(), cell.df_edges.copy()

            id_offset = 0 if not all_nodes_list else (all_nodes_list[-1]['id'].max() + 1)
            
            gap = gap_mm_stack if j == 0 and i > 0 else gap_mm_cell
            x_offset = 0 if i == 0 and j == 0 else last_x_max + gap

            nodes['x_mm'] += x_offset
            nodes['id'] += id_offset
            edges['source'] += id_offset
            edges['target'] += id_offset
            
            all_nodes_list.append(nodes)
            all_edges_list.append(edges)
            last_x_max = nodes['x_mm'].max()

    module_nodes = pd.concat(all_nodes_list, ignore_index=True)
    module_edges = pd.concat(all_edges_list, ignore_index=True)

    # 2. Alle Tab-Verbindungen erstellen
    new_edges = []
    current_id = module_nodes['id'].max() + 1
    
    # Busbar Plus
    # KORREKTUR: self.module_idx durch module_idx ersetzt
    busbar_plus_node = PMMNode(current_id, 'busbar_plus', module_nodes['x_mm'].min() - 50, CELL_WIDTH_Z_MM / 2, BUSBAR_MASS_KG, BUSBAR_CP_J_KGK, 0, 0, module_idx).to_dict()
    module_nodes = pd.concat([module_nodes, pd.DataFrame([busbar_plus_node])], ignore_index=True)
    first_anode = module_nodes[(module_nodes['stack_idx'] == 1) & (module_nodes['cell_idx'] == 1) & (module_nodes['type'] == 'anode_tab')]
    new_edges.append(PMMEdge(current_id, int(first_anode['id'].iloc[0]), 0, 0, 'busbar_to_anode', (0,1), (0,1), module_idx).to_dict())
    current_id += 1

    for i in range(num_stacks):
        for j in range(cells_per_stack):
            if i == num_stacks - 1 and j == cells_per_stack - 1: continue

            is_last_cell_in_stack = (j == cells_per_stack - 1)
            
            current_stack_idx = i + 1
            current_cell_idx = j + 1
            
            next_stack_idx = i + 2 if is_last_cell_in_stack else current_stack_idx
            next_cell_idx = 1 if is_last_cell_in_stack else current_cell_idx + 1

            cathode = module_nodes[(module_nodes['stack_idx'] == current_stack_idx) & (module_nodes['cell_idx'] == current_cell_idx) & (module_nodes['type'] == 'cathode_tab')]
            anode = module_nodes[(module_nodes['stack_idx'] == next_stack_idx) & (module_nodes['cell_idx'] == next_cell_idx) & (module_nodes['type'] == 'anode_tab')]
            
            if is_last_cell_in_stack:
                verbinder_x = (cathode['x_mm'].iloc[0] + anode['x_mm'].iloc[0]) / 2
                verbinder_z = cathode['z_mm'].iloc[0]
                # KORREKTUR: self.module_idx durch module_idx ersetzt
                verbinder_node = PMMNode(current_id, 'stack_connector', verbinder_x, verbinder_z, STACK_CONNECTOR_MASS_KG, STACK_CONNECTOR_CP_J_KGK, 0, 0, module_idx).to_dict()
                module_nodes = pd.concat([module_nodes, pd.DataFrame([verbinder_node])], ignore_index=True)
                
                # KORREKTUR: self.module_idx durch module_idx ersetzt
                new_edges.append(PMMEdge(int(cathode['id'].iloc[0]), current_id, 0, 0, 'cathode_to_connector', (current_cell_idx, 0), (current_stack_idx, 0), module_idx).to_dict())
                new_edges.append(PMMEdge(current_id, int(anode['id'].iloc[0]), 0, 0, 'connector_to_anode', (0, next_cell_idx), (0, next_stack_idx), module_idx).to_dict())
                current_id += 1
            else:
                # KORREKTUR: self.module_idx durch module_idx ersetzt
                new_edges.append(PMMEdge(int(cathode['id'].iloc[0]), int(anode['id'].iloc[0]), 0, 0, 'inter_cell_conn_x', (current_cell_idx, next_cell_idx), current_stack_idx, module_idx).to_dict())

    # Busbar Minus
    # KORREKTUR: self.module_idx durch module_idx ersetzt
    busbar_minus_node = PMMNode(current_id, 'busbar_minus', module_nodes['x_mm'].max() + 50, CELL_WIDTH_Z_MM / 2, BUSBAR_MASS_KG, BUSBAR_CP_J_KGK, 0, 0, module_idx).to_dict()
    module_nodes = pd.concat([module_nodes, pd.DataFrame([busbar_minus_node])], ignore_index=True)
    last_cathode = module_nodes[(module_nodes['stack_idx'] == num_stacks) & (module_nodes['cell_idx'] == cells_per_stack) & (module_nodes['type'] == 'cathode_tab')]
    # KORREKTUR: self.module_idx durch module_idx ersetzt
    new_edges.append(PMMEdge(int(last_cathode['id'].iloc[0]), current_id, 0, 0, 'cathode_to_busbar', (cells_per_stack, 0), (num_stacks, 0), module_idx).to_dict())
    current_id += 1
    
    module_edges = pd.concat([module_edges, pd.DataFrame(new_edges)], ignore_index=True)

    # +++ KORREKTUR: Finale Verschiebung des gesamten Moduls +++
    x_shift = module_nodes['x_mm'].min()
    module_nodes['x_mm'] -= x_shift

    # 3. Zentrale Modul-Knoten erstellen
    midpoint_x = (module_nodes['x_mm'].min() + module_nodes['x_mm'].max()) / 2
    central_nodes_list = [
        # KORREKTUR: self.module_idx durch module_idx ersetzt
        PMMNode(current_id, 'cooling_plate_top', midpoint_x, CELL_WIDTH_Z_MM + Z_COOLING_PLATE_OFFSET_MM, 0, 0, 0, 0, module_idx).to_dict(),
        PMMNode(current_id + 1, 'cooling_plate_bottom', midpoint_x, -Z_COOLING_PLATE_OFFSET_MM, 0, 0, 0, 0, module_idx).to_dict(),
        PMMNode(current_id + 2, 'ambient_top', midpoint_x, CELL_WIDTH_Z_MM + Z_AMBIENT_OFFSET_MM, 0, 0, 0, 0, module_idx).to_dict(),
        PMMNode(current_id + 3, 'ambient_bottom', midpoint_x, -Z_AMBIENT_OFFSET_MM, 0, 0, 0, 0, module_idx).to_dict()
    ]
    central_ids = {'cooling_plate_top': current_id, 'cooling_plate_bottom': current_id + 1, 'ambient_top': current_id + 2, 'ambient_bottom': current_id + 3}
    module_nodes = pd.concat([module_nodes, pd.DataFrame(central_nodes_list)], ignore_index=True)

    # 4. Alle Gapfiller mit den zentralen Knoten verbinden
    central_edges = []
    for _, row in module_nodes[module_nodes['type'] == 'gapfiller_top'].iterrows():
        # KORREKTUR: self.module_idx durch module_idx ersetzt
        central_edges.append(PMMEdge(int(row['id']), central_ids['cooling_plate_top'], 0, 0, 'inter_layer_z', (row['cell_idx'], 0), (row['stack_idx'], 0), module_idx).to_dict())
    for _, row in module_nodes[module_nodes['type'] == 'gapfiller_bottom'].iterrows():
        # KORREKTUR: self.module_idx durch module_idx ersetzt
        central_edges.append(PMMEdge(int(row['id']), central_ids['cooling_plate_bottom'], 0, 0, 'inter_layer_z', (row['cell_idx'], 0), (row['stack_idx'], 0), module_idx).to_dict())
    
    # KORREKTUR: self.module_idx durch module_idx ersetzt
    central_edges.append(PMMEdge(central_ids['cooling_plate_top'], central_ids['ambient_top'], 0, 0, 'z_conn', 0, 0, module_idx).to_dict())
    central_edges.append(PMMEdge(central_ids['cooling_plate_bottom'], central_ids['ambient_bottom'], 0, 0, 'z_conn', 0, 0, module_idx).to_dict())
    module_edges = pd.concat([module_edges, pd.DataFrame(central_edges)], ignore_index=True)

    # --- KORREKTUR START ---
    # Wir rufen wieder die zentrale Normalisierungsfunktion auf,
    # um eine konsistente x- und z-Position für alle Modelle zu gewährleisten.
    module_nodes = normalize_coordinates(module_nodes, "GT Module")
    # --- KORREKTUR ENDE ---

    # 5. Finale Spalten und Export
    nodes, edges = ensure_final_structure(module_nodes, module_edges)

    print(f"Anzahl Knoten (GT Modul): {len(nodes)}")
    print(f"Anzahl Kanten (GT Modul): {len(edges)}")

    export_data(nodes, edges, output_dir="PMM_Output_GT_Module")
    plot_graph(nodes, edges, "gt_module.png", output_dir="PMM_Output_GT_Module")
    print("Ground-Truth Modul erfolgreich exportiert.\n")

def create_pack_and_export(num_modules=2, num_stacks_per_module=4, cells_per_stack=8):
    print(f"--- Erstelle detailliertes Pack mit {num_modules} Modulen ---")
    all_modules = []
    for m in range(num_modules):
        all_stacks = []
        for i in range(num_stacks_per_module):
            cell_list = [DetailedPMMCell(cell_idx=j+1, stack_idx=i+1, module_idx=m+1) for j in range(cells_per_stack)]
            for cell in cell_list: cell.create_nodes(); cell.create_edges()
            stack = PMMStack(cells=cell_list, gap_mm=0.45); stack.build()
            all_stacks.append(stack)
        module = PMMModule(stacks=all_stacks, gap_mm_stack=36.75, module_idx=m+1); module.build()
        all_modules.append(module)
    pack = PMMBatteryPack(modules=all_modules, gap_mm_module=136.75); pack.build()
    pack.nodes = normalize_coordinates(pack.nodes, "pack")
    nodes, edges = ensure_final_structure(pack.nodes, pack.edges)
    export_data(nodes, edges, "PMM_Input_Detailed_Battery")
    print("Pack erfolgreich exportiert.\n")

def create_ground_truth_pack_and_export(num_modules=2, num_stacks_per_module=4, cells_per_stack=8, 
                                        gap_mm_cell=13.7, gap_mm_stack=50.0, gap_mm_module=100.0):
    """ Erstellt ein komplettes Ground-Truth-Batteriepack aus mehreren GT-Modulen. """
    print(f"--- Erstelle Ground-Truth Pack mit {num_modules} Modulen ---")

    all_module_nodes = []
    all_module_edges = []

    # 1. Erstelle jedes Modul einzeln und in sich geschlossen (Diese Logik war schon korrekt)
    for m in range(num_modules):
        module_idx = m + 1
        print(f"  - Erstelle GT Modul {module_idx}...")
        
        # (Der Code zum Erstellen eines einzelnen Moduls bleibt hier unverändert)
        single_module_nodes_list = []
        single_module_edges_list = []
        last_x_max_in_module = 0
        for i in range(num_stacks_per_module):
            stack_idx = i + 1
            for j in range(cells_per_stack):
                cell_idx = j + 1
                cell = GroundTruthPMMCell(cell_idx=cell_idx, stack_idx=stack_idx, module_idx=module_idx, standalone=False)
                cell.create_nodes()
                cell.create_edges()
                nodes, edges = cell.df_nodes.copy(), cell.df_edges.copy()

                id_offset = 0 if not single_module_nodes_list else (single_module_nodes_list[-1]['id'].max() + 1)
                gap = gap_mm_stack if j == 0 and i > 0 else gap_mm_cell
                x_offset = 0 if i == 0 and j == 0 else last_x_max_in_module + gap

                nodes['x_mm'] += x_offset
                nodes['id'] += id_offset
                edges['source'] += id_offset
                edges['target'] += id_offset
                single_module_nodes_list.append(nodes)
                single_module_edges_list.append(edges)
                last_x_max_in_module = nodes['x_mm'].max()

        single_module_nodes = pd.concat(single_module_nodes_list, ignore_index=True)
        single_module_edges = pd.concat(single_module_edges_list, ignore_index=True)

        module_new_edges = []
        current_id = single_module_nodes['id'].max() + 1
        busbar_plus_node = PMMNode(current_id, 'busbar_plus', single_module_nodes['x_mm'].min() - 50, CELL_WIDTH_Z_MM / 2, BUSBAR_MASS_KG, BUSBAR_CP_J_KGK, 0, 0, module_idx).to_dict()
        single_module_nodes = pd.concat([single_module_nodes, pd.DataFrame([busbar_plus_node])], ignore_index=True)
        first_anode = single_module_nodes[(single_module_nodes['stack_idx'] == 1) & (single_module_nodes['cell_idx'] == 1) & (single_module_nodes['type'] == 'anode_tab')]
        module_new_edges.append(PMMEdge(current_id, int(first_anode['id'].iloc[0]), 0, 0, 'busbar_to_anode', (0,1), (0,1), module_idx).to_dict())
        current_id += 1
        for i in range(num_stacks_per_module):
            for j in range(cells_per_stack):
                if i == num_stacks_per_module - 1 and j == cells_per_stack - 1: continue
                is_last_cell_in_stack = (j == cells_per_stack - 1)
                cathode = single_module_nodes[(single_module_nodes['stack_idx'] == i + 1) & (single_module_nodes['cell_idx'] == j + 1) & (single_module_nodes['type'] == 'cathode_tab')]
                if is_last_cell_in_stack:
                    anode = single_module_nodes[(single_module_nodes['stack_idx'] == i + 2) & (single_module_nodes['cell_idx'] == 1) & (single_module_nodes['type'] == 'anode_tab')]
                    verbinder_node = PMMNode(current_id, 'stack_connector', (cathode['x_mm'].iloc[0] + anode['x_mm'].iloc[0]) / 2, cathode['z_mm'].iloc[0], 0,0,0,0,module_idx).to_dict()
                    single_module_nodes = pd.concat([single_module_nodes, pd.DataFrame([verbinder_node])], ignore_index=True)
                    module_new_edges.append(PMMEdge(int(cathode['id'].iloc[0]), current_id, 0, 0, 'cathode_to_connector', 0,0,module_idx).to_dict())
                    module_new_edges.append(PMMEdge(current_id, int(anode['id'].iloc[0]), 0, 0, 'connector_to_anode', 0,0,module_idx).to_dict())
                    current_id += 1
                else:
                    anode = single_module_nodes[(single_module_nodes['stack_idx'] == i + 1) & (single_module_nodes['cell_idx'] == j + 2) & (single_module_nodes['type'] == 'anode_tab')]
                    module_new_edges.append(PMMEdge(int(cathode['id'].iloc[0]), int(anode['id'].iloc[0]), 0, 0, 'inter_cell_conn_x', 0,0,module_idx).to_dict())
        busbar_minus_node = PMMNode(current_id, 'busbar_minus', single_module_nodes['x_mm'].max() + 50, CELL_WIDTH_Z_MM / 2, BUSBAR_MASS_KG, BUSBAR_CP_J_KGK, 0, 0, module_idx).to_dict()
        single_module_nodes = pd.concat([single_module_nodes, pd.DataFrame([busbar_minus_node])], ignore_index=True)
        last_cathode = single_module_nodes[(single_module_nodes['stack_idx'] == num_stacks_per_module) & (single_module_nodes['cell_idx'] == cells_per_stack) & (single_module_nodes['type'] == 'cathode_tab')]
        module_new_edges.append(PMMEdge(int(last_cathode['id'].iloc[0]), current_id, 0, 0, 'cathode_to_busbar', 0,0,module_idx).to_dict())
        single_module_edges = pd.concat([single_module_edges, pd.DataFrame(module_new_edges)], ignore_index=True)
        all_module_nodes.append(single_module_nodes)
        all_module_edges.append(single_module_edges)

    # --- KORREKTUR START ---
    # 2. Module schrittweise zu einem Pack zusammenfügen
    pack_nodes = pd.DataFrame()
    pack_edges = pd.DataFrame()
    last_x_max_in_pack = 0
    
    for i in range(len(all_module_nodes)):
        nodes, edges = all_module_nodes[i].copy(), all_module_edges[i].copy()
        
        if i > 0:
            # Berechne die Offsets basierend auf dem bereits existierenden Pack
            id_offset = pack_nodes['id'].max() + 1
            # Der x_offset wird vom rechten Rand des vorherigen Moduls berechnet
            x_offset = last_x_max_in_pack + gap_mm_module - nodes['x_mm'].min()

            # Wende die Offsets auf das aktuelle Modul an
            nodes['x_mm'] += x_offset
            nodes['id'] += id_offset
            edges['source'] += id_offset
            edges['target'] += id_offset

        # Füge das (ggf. verschobene) Modul zum Pack hinzu
        pack_nodes = pd.concat([pack_nodes, nodes], ignore_index=True)
        pack_edges = pd.concat([pack_edges, edges], ignore_index=True)
        
        # Aktualisiere die maximale x-Position für die nächste Iteration
        last_x_max_in_pack = pack_nodes['x_mm'].max()
    # --- KORREKTUR ENDE ---
        
    # 3. Die finale Kante zwischen den Modulen erstellen (Logik war schon korrekt)
    final_connection_edge = []
    for i in range(num_modules - 1):
        busbar_minus_a = pack_nodes[(pack_nodes['module_idx'] == i + 1) & (pack_nodes['type'] == 'busbar_minus')]
        busbar_plus_b = pack_nodes[(pack_nodes['module_idx'] == i + 2) & (pack_nodes['type'] == 'busbar_plus')]
        final_connection_edge.append(PMMEdge(int(busbar_minus_a['id'].iloc[0]), int(busbar_plus_b['id'].iloc[0]), 0, 0, 'inter_module_busbar', 0,0,0).to_dict())

    pack_edges = pd.concat([pack_edges, pd.DataFrame(final_connection_edge)], ignore_index=True)
    
    # 4. EIN Satz zentraler Pack-Knoten und Verbindungen (Logik war schon korrekt)
    current_id = pack_nodes['id'].max() + 1
    midpoint_x = (pack_nodes['x_mm'].min() + pack_nodes['x_mm'].max()) / 2
    central_nodes_list = [
        PMMNode(current_id, 'cooling_plate_top', midpoint_x, CELL_WIDTH_Z_MM + Z_COOLING_PLATE_OFFSET_MM, 0, 0, 0, 0, 0).to_dict(),
        PMMNode(current_id + 1, 'cooling_plate_bottom', midpoint_x, -Z_COOLING_PLATE_OFFSET_MM, 0, 0, 0, 0, 0).to_dict(),
        PMMNode(current_id + 2, 'ambient_top', midpoint_x, CELL_WIDTH_Z_MM + Z_AMBIENT_OFFSET_MM, 0, 0, 0, 0, 0).to_dict(),
        PMMNode(current_id + 3, 'ambient_bottom', midpoint_x, -Z_AMBIENT_OFFSET_MM, 0, 0, 0, 0, 0).to_dict()
    ]
    central_ids = {'cooling_plate_top': current_id, 'cooling_plate_bottom': current_id + 1, 'ambient_top': current_id + 2, 'ambient_bottom': current_id + 3}
    pack_nodes = pd.concat([pack_nodes, pd.DataFrame(central_nodes_list)], ignore_index=True)

    central_edges = []
    for _, row in pack_nodes[pack_nodes['type'] == 'gapfiller_top'].iterrows():
        central_edges.append(PMMEdge(int(row['id']), central_ids['cooling_plate_top'], 0, 0, 'inter_layer_z', (row['cell_idx'], 0), (row['stack_idx'], 0), (row['module_idx'], 0)).to_dict())
    for _, row in pack_nodes[pack_nodes['type'] == 'gapfiller_bottom'].iterrows():
        central_edges.append(PMMEdge(int(row['id']), central_ids['cooling_plate_bottom'], 0, 0, 'inter_layer_z', (row['cell_idx'], 0), (row['stack_idx'], 0), (row['module_idx'], 0)).to_dict())
    
    central_edges.append(PMMEdge(central_ids['cooling_plate_top'], central_ids['ambient_top'], 0, 0, 'z_conn', 0, 0, 0).to_dict())
    central_edges.append(PMMEdge(central_ids['cooling_plate_bottom'], central_ids['ambient_bottom'], 0, 0, 'z_conn', 0, 0, 0).to_dict())
    pack_edges = pd.concat([pack_edges, pd.DataFrame(central_edges)], ignore_index=True)

    # --- KORREKTUR START ---
    # Auch hier rufen wir wieder die zentrale Normalisierungsfunktion auf.
    pack_nodes = normalize_coordinates(pack_nodes, "GT Pack")
    # --- KORREKTUR ENDE ---

    # 5. Finale Spalten und Export
    nodes, edges = ensure_final_structure(pack_nodes, pack_edges)
    
    print(f"Anzahl Knoten (GT Pack): {len(nodes)}")
    print(f"Anzahl Kanten (GT Pack): {len(edges)}")
    
    export_data(nodes, edges, output_dir="PMM_Output_GT_Pack")
    plot_graph(nodes, edges, "gt_pack.png", output_dir="PMM_Output_GT_Pack")
    print("Ground-Truth Pack erfolgreich exportiert.\n")

# =========================================
# HAUPTSKRIPT
# =========================================
if __name__ == "__main__":
    # --- Detaillierte Modelle ---
    # create_detailed_cell_and_export(module_idx=1)
    # create_detailed_stack_and_export(num_cells=8, module_idx=1)
    # create_module_and_export(num_stacks=4, cells_per_stack=8, module_idx=1)
    # create_pack_and_export(num_modules=2)
    # create_pack_and_export(num_modules=3)
    
    # --- Ground-Truth Modelle ---
    create_ground_truth_cell_and_export(module_idx=1)
    create_ground_truth_stack_and_export(num_cells=8, module_idx=1)
    create_ground_truth_module_and_export(module_idx=1)
    create_ground_truth_pack_and_export(num_modules=2)