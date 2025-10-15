import pandas as pd
import numpy as np
from scipy.spatial import cKDTree
import os

# Kopie der Funktion aus finetune.py
def create_labels(nodes_det_df, nodes_gt_df):
    print("\n" + "="*20 + " FÜHRE create_labels AUS " + "="*20)
    cluster_labels = -np.ones(len(nodes_det_df), dtype=int)

    cell_specific_types = ['cell', 'anode_tab', 'cathode_tab', 'gapfiller_top', 'gapfiller_bottom']
    shared_types = ['cooling_plate_top', 'cooling_plate_bottom', 'ambient_top', 'ambient_bottom', 'busbar_plus', 'busbar_minus']

    print("\n--- DEBUG: DURCHLAUF FÜR ZELL-SPEZIFISCHE KNOTEN ---")
    id_columns_specific = ['module_idx', 'stack_idx', 'cell_idx', 'type']
    det_specific = nodes_det_df[nodes_det_df['type'].isin(cell_specific_types)].copy()
    gt_specific = nodes_gt_df[nodes_gt_df['type'].isin(cell_specific_types)].copy()
    print(f"Gefunden: {len(det_specific)} detaillierte und {len(gt_specific)} GT-Knoten.")
    if not det_specific.empty and not gt_specific.empty:
        assign_labels_for_subset(cluster_labels, det_specific, gt_specific, id_columns_specific)

    print("\n--- DEBUG: DURCHLAUF FÜR GETEILTE KNOTEN ---")
    id_columns_shared = ['module_idx', 'stack_idx', 'type']
    det_shared = nodes_det_df[nodes_det_df['type'].isin(shared_types)].copy()
    gt_shared = nodes_gt_df[nodes_gt_df['type'].isin(shared_types)].copy()
    print(f"Gefunden: {len(det_shared)} detaillierte und {len(gt_shared)} GT-Knoten.")
    if not det_shared.empty and not gt_shared.empty:
        assign_labels_for_subset(cluster_labels, det_shared, gt_shared, id_columns_shared)

    return cluster_labels

def assign_labels_for_subset(cluster_labels, det_df, gt_df, id_columns):
    print(f"Versuche Zuweisung mit den Spalten: {id_columns}")

    valid_id_columns = [col for col in id_columns if col in det_df.columns and col in gt_df.columns]
    if len(valid_id_columns) != len(id_columns):
        print(f"WARNUNG: Nicht alle Spalten in beiden DFs gefunden! Nutze nur: {valid_id_columns}")

    for col in valid_id_columns:
        # Wichtig: Konvertiere zu String VOR dem Groupby
        det_df[col] = pd.to_numeric(det_df[col], errors='coerce').fillna(-1).astype(int).astype(str)
        gt_df[col] = pd.to_numeric(gt_df[col], errors='coerce').fillna(-1).astype(int).astype(str)

    successful_matches = 0
    for name, group_gt in gt_df.groupby(valid_id_columns):
        if group_gt.empty: continue

        mask = pd.Series(True, index=det_df.index)
        name_tuple = name if isinstance(name, tuple) else (name,)
        for i, col_name in enumerate(valid_id_columns):
            mask &= (det_df[col_name] == name_tuple[i])
        group_det = det_df[mask]

        if not group_det.empty:
            successful_matches += 1

    print(f"Anzahl erfolgreicher Gruppen-Matches: {successful_matches} / {gt_df.groupby(valid_id_columns).ngroups}")


if __name__ == '__main__':
    # --- BITTE PFADE ANPASSEN, FALLS NÖTIG ---
    detailed_path = './PMM_Input_Detailed_Stack/nodes.csv'
    gt_path = './PMM_Output_GT_Stack/nodes.csv'

    print(f"Lade detaillierte Datei: {detailed_path}")
    try:
        # Lade die CSVs ohne dtype Spezifikation, um die rohen Datentypen zu sehen
        nodes_det_df = pd.read_csv(detailed_path)
        print("INFO: Detaillierte Datei geladen. Spalten und Typen:")
        nodes_det_df.info()
    except FileNotFoundError:
        print(f"FATAL: Detaillierte Datei nicht gefunden unter {detailed_path}")
        exit()

    print(f"\nLade Ground-Truth Datei: {gt_path}")
    try:
        nodes_gt_df = pd.read_csv(gt_path)
        print("INFO: Ground-Truth Datei geladen. Spalten und Typen:")
        nodes_gt_df.info()
    except FileNotFoundError:
        print(f"FATAL: Ground-Truth Datei nicht gefunden unter {gt_path}")
        exit()

    # Führe die Funktion aus
    final_labels = create_labels(nodes_det_df, nodes_gt_df)

    # Finale Analyse
    print("\n" + "="*20 + " FINALES ERGEBNIS " + "="*20)
    unique, counts = np.unique(final_labels, return_counts=True)
    print("Ergebnis der Label-Zuweisung:")
    print(dict(zip(unique, counts)))

    if len(unique) == 1 and unique[0] == -1:
        print("\n\n>>> FEHLER: Es wurden KEINE gültigen Labels zugewiesen! Alle sind -1.")
    elif len(unique) > 1:
        print(f"\n\n>>> ERFOLG: Es wurden {np.sum(counts[unique != -1])} Knoten erfolgreich {len(unique)-1} Clustern zugewiesen.")