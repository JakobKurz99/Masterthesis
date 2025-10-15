# battery_model.py

import numpy as np
import pandas as pd
from config import * # Importiere alle Konstanten

# =========================================
# 1) DATENKLASSEN (NODE & EDGE)
# =========================================
class PMMNode:
    def __init__(self, node_id, node_type, x_mm, z_mm, mass_kg, c_th_JK, cell_idx, stack_idx, module_idx): 
        self.id, self.type, self.x_mm, self.z_mm, self.mass_kg, self.c_th_JK, self.cell_idx, self.stack_idx, self.module_idx = \
            node_id, node_type, x_mm, z_mm, mass_kg, c_th_JK, cell_idx, stack_idx, module_idx 
    def to_dict(self): return self.__dict__

class PMMEdge:
    def __init__(self, source, target, r_th_K_W, r_el_Ohm, edge_type, cell_idx, stack_idx, module_idx): 
        if source > target:
            source, target = target, source

        self.source, self.target, self.r_th_K_W, self.r_el_Ohm, self.type, self.cell_idx, self.stack_idx, self.module_idx = \
            source, target, r_th_K_W, r_el_Ohm, edge_type, cell_idx, stack_idx, module_idx 
    def to_dict(self): return self.__dict__

# =========================================
# 2) KOMPONENTEN-KLASSEN
# =========================================
class BasePMMCell:
    def __init__(self, cell_idx: int, stack_idx: int, module_idx: int): # NEU
        self.cell_idx, self.stack_idx, self.module_idx = cell_idx, stack_idx, module_idx # NEU
        self.nodes, self.edges, self.node_id, self.df_nodes, self.df_edges = [], [], 0, None, None
    
    def create_nodes(self):
        raise NotImplementedError("Diese Methode muss in einer Subklasse implementiert werden.")

    def create_edges(self):
        raise NotImplementedError("Diese Methode muss in einer Subklasse implementiert werden.")

    def _add_edge_features(self):
        self.df_nodes = pd.DataFrame(self.nodes)
        node_dict = self.df_nodes.set_index('id').to_dict('index')
        df_e = pd.DataFrame(self.edges)
        
        source_types = df_e['source'].map(lambda x: node_dict.get(x, {}).get('type'))
        target_types = df_e['target'].map(lambda x: node_dict.get(x, {}).get('type'))
        
        source_coords = df_e['source'].map(lambda x: node_dict.get(x, {'x_mm': np.nan, 'z_mm': np.nan}))
        target_coords = df_e['target'].map(lambda x: node_dict.get(x, {'x_mm': np.nan, 'z_mm': np.nan}))

        df_e['source_type'] = source_types
        df_e['target_type'] = target_types
        df_e['dx_mm'] = [t['x_mm'] - s['x_mm'] for s, t in zip(source_coords, target_coords)]
        df_e['dz_mm'] = [t['z_mm'] - s['z_mm'] for s, t in zip(source_coords, target_coords)]
        df_e['length_mm'] = np.sqrt(df_e['dx_mm']**2 + df_e['dz_mm']**2)
        
        self.df_edges = df_e

class DetailedPMMCell(BasePMMCell):
    def __init__(self, cell_idx: int, stack_idx: int, module_idx: int): # NEU
        super().__init__(cell_idx, stack_idx, module_idx) # NEU
        self.idx_anode_start = None
        self.idx_cathode_start = None
        self.idx_cell_end = None
        self.rth_x_cp_kw = None
        self.rth_x_ambient_kw = None
        self.rth_diag_cell_gf = None
        self.rth_diag_gf_cp = None
        self.rth_diag_cp_amb = None

    def create_nodes(self):
        node_mass_kg = CELL_MASS_KG / (NUM_POINTS_X * NUM_POINTS_Z)
        node_c_th_JK = node_mass_kg * CELL_SPECIFIC_HEAT_J_KGK
        x_points_cell = np.linspace(0, CELL_LENGTH_X_MM, NUM_POINTS_X)
        z_points_cell = np.linspace(0, CELL_WIDTH_Z_MM, NUM_POINTS_Z)

        for i in range(NUM_POINTS_Z):
            for j in range(NUM_POINTS_X):
                n = PMMNode(self.node_id, 'cell', x_points_cell[j], z_points_cell[i], node_mass_kg, node_c_th_JK, self.cell_idx, self.stack_idx, self.module_idx)
                self.nodes.append(n.to_dict())
                self.node_id += 1
        self.idx_cell_end = self.node_id

        mass_gapfiller_kg = (DX_MM * CELL_LENGTH_X_MM / NUM_POINTS_X) * (CELL_WIDTH_Z_MM + Z_GAPFILLER_OFFSET_MM) * THICK_GAPFILLER_MM * RHO_GAPFILLER_KG_MM3
        c_th_gapfiller_JK = mass_gapfiller_kg * CP_GAPFILLER_J_KGK
        mass_cp_kg = (DX_MM * CELL_LENGTH_X_MM / NUM_POINTS_X) * (CELL_WIDTH_Z_MM + Z_COOLING_PLATE_OFFSET_MM) * THICK_COOLING_PLATE_MM * RHO_COOLING_PLATE_KG_MM3
        c_th_cp_JK = mass_cp_kg * CP_COOLING_PLATE_J_KGK
        mass_ambient_kg = 1e6
        c_th_ambient_JK = 1e9

        x_points_ext = np.linspace(0, CELL_LENGTH_X_MM, NUM_POINTS_X)
        for j in range(NUM_POINTS_X):
            for layer, z_val, m, c in [
                ('gapfiller_top', CELL_WIDTH_Z_MM + Z_GAPFILLER_OFFSET_MM, mass_gapfiller_kg, c_th_gapfiller_JK),
                ('cooling_plate_top', CELL_WIDTH_Z_MM + Z_COOLING_PLATE_OFFSET_MM, mass_cp_kg, c_th_cp_JK),
                ('ambient_top', CELL_WIDTH_Z_MM + Z_AMBIENT_OFFSET_MM, mass_ambient_kg, c_th_ambient_JK),
                ('gapfiller_bottom', -Z_GAPFILLER_OFFSET_MM, mass_gapfiller_kg, c_th_gapfiller_JK),
                ('cooling_plate_bottom', -Z_COOLING_PLATE_OFFSET_MM, mass_cp_kg, c_th_cp_JK),
                ('ambient_bottom', -Z_AMBIENT_OFFSET_MM, mass_ambient_kg, c_th_ambient_JK)
                ]:
                self.nodes.append(PMMNode(self.node_id, layer, x_points_ext[j], z_val, m, c, self.cell_idx, self.stack_idx, self.module_idx).to_dict())
                self.node_id += 1

        num_points_tab_x = int(X_TAB_LENGTH_MM / DX_MM) + 1
        start_idx_z = int(np.where(z_points_cell >= (CELL_WIDTH_Z_MM - Z_TAB_WIDTH_MM) / 2)[0][0])
        z_points_tab = z_points_cell[start_idx_z:int(np.where(z_points_cell <= (CELL_WIDTH_Z_MM + Z_TAB_WIDTH_MM) / 2)[0][-1]) + 1]
        num_points_tab_z = len(z_points_tab)

        self.idx_anode_start = self.node_id
        x_points_anode = np.linspace(-X_TAB_LENGTH_MM, -DX_MM, num_points_tab_x)
        mass_anode_tab_node = (X_TAB_LENGTH_MM * Z_TAB_WIDTH_MM * THICK_TAB_MM * RHO_ANODE_TAB_KG_MM3) / (num_points_tab_x * num_points_tab_z)
        c_th_anode_tab_JK = mass_anode_tab_node * CP_ANODE_TAB_J_KGK
        for i in range(num_points_tab_z):
            for j in range(num_points_tab_x):
                self.nodes.append(PMMNode(self.node_id, 'anode_tab', x_points_anode[j], z_points_tab[i], mass_anode_tab_node, c_th_anode_tab_JK, self.cell_idx, self.stack_idx, self.module_idx).to_dict())
                self.node_id += 1

        self.idx_cathode_start = self.node_id
        x_points_cathode = np.linspace(CELL_LENGTH_X_MM + DX_MM, CELL_LENGTH_X_MM + X_TAB_LENGTH_MM, num_points_tab_x)
        mass_cathode_tab_node = (X_TAB_LENGTH_MM * Z_TAB_WIDTH_MM * THICK_TAB_MM * RHO_CATHODE_TAB_KG_MM3) / (num_points_tab_x * num_points_tab_z)
        c_th_cathode_tab_JK = mass_cathode_tab_node * CP_CATHODE_TAB_J_KGK
        for i in range(num_points_tab_z):
            for j in range(num_points_tab_x):
                self.nodes.append(PMMNode(self.node_id, 'cathode_tab', x_points_cathode[j], z_points_tab[i], mass_cathode_tab_node, c_th_cathode_tab_JK, self.cell_idx, self.stack_idx, self.module_idx).to_dict())
                self.node_id += 1

        self.df_nodes = pd.DataFrame(self.nodes)
        self.z_points_cell = z_points_cell
        self.z_points_tab = z_points_tab
        self.start_idx_z = start_idx_z
        self.num_points_tab_x = num_points_tab_x
        self.num_points_tab_z = num_points_tab_z

    def create_edges(self):
        a_x_mm2 = DZ_MM * CELL_THICK_Y_MM
        a_z_mm2 = DX_MM * CELL_THICK_Y_MM
        rth_x_cell_kw = DX_MM / (LAMBDA_X_W_MMK * a_x_mm2)
        rth_z_cell_kw = DZ_MM / (LAMBDA_Z_W_MMK * a_z_mm2)
        rth_diag_cell_kw = np.sqrt(DX_MM**2 + DZ_MM**2) / DX_MM * rth_x_cell_kw
        dx_tab = X_TAB_LENGTH_MM / (self.num_points_tab_x - 1) if self.num_points_tab_x > 1 else 0
        dz_tab = DZ_MM
        a_tab_x_mm2 = (Z_TAB_WIDTH_MM / self.num_points_tab_z) * THICK_TAB_MM
        a_tab_z_mm2 = (X_TAB_LENGTH_MM / self.num_points_tab_x) * THICK_TAB_MM if self.num_points_tab_x > 0 else 0
        rth_tab_x_anode_kw = (X_TAB_LENGTH_MM / self.num_points_tab_x) / (LAMBDA_ANODE_TAB_W_MMK * a_tab_x_mm2) if self.num_points_tab_x > 0 and LAMBDA_ANODE_TAB_W_MMK > 0 and a_tab_x_mm2 > 0 else 0
        rth_tab_z_anode_kw = (Z_TAB_WIDTH_MM / self.num_points_tab_z) / (LAMBDA_ANODE_TAB_W_MMK * a_tab_z_mm2) if self.num_points_tab_z > 0 and LAMBDA_ANODE_TAB_W_MMK > 0 and a_tab_z_mm2 > 0 else 0
        rth_tab_x_cathode_kw = (X_TAB_LENGTH_MM / self.num_points_tab_x) / (LAMBDA_CATHODE_TAB_W_MMK * a_tab_x_mm2) if self.num_points_tab_x > 0 and LAMBDA_CATHODE_TAB_W_MMK > 0 and a_tab_x_mm2 > 0 else 0
        rth_tab_z_cathode_kw = (Z_TAB_WIDTH_MM / self.num_points_tab_z) / (LAMBDA_CATHODE_TAB_W_MMK * a_tab_z_mm2) if self.num_points_tab_z > 0 and LAMBDA_CATHODE_TAB_W_MMK > 0 and a_tab_z_mm2 > 0 else 0
        rth_diag_anode_kw = np.sqrt(dx_tab**2 + dz_tab**2) / dx_tab * rth_tab_x_anode_kw if dx_tab > 0 else 0
        rth_diag_cathode_kw = np.sqrt(dx_tab**2 + dz_tab**2) / dx_tab * rth_tab_x_cathode_kw if dx_tab > 0 else 0

        self.rth_x_gapfiller_kw = DX_MM / (LAMBDA_GAPFILLER_W_MMK * CELL_LENGTH_X_MM * THICK_GAPFILLER_MM) if LAMBDA_GAPFILLER_W_MMK > 0 and CELL_LENGTH_X_MM > 0 and THICK_GAPFILLER_MM > 0 else 0
        self.rth_x_cp_kw = DX_MM / (LAMBDA_COOLING_PLATE_W_MMK * CELL_LENGTH_X_MM * THICK_COOLING_PLATE_MM) if LAMBDA_COOLING_PLATE_W_MMK > 0 and CELL_LENGTH_X_MM > 0 and THICK_COOLING_PLATE_MM > 0 else 0
        self.rth_x_ambient_kw = 1e-3
        self.rth_diag_cell_gf = 5.0 * 1.5
        self.rth_diag_gf_cp = 5.0 * 1.5
        self.rth_diag_cp_amb = 10.0 * 1.5

        for i in range(NUM_POINTS_Z):
            for j in range(NUM_POINTS_X):
                current_node_id = i * NUM_POINTS_X + j
                if j < NUM_POINTS_X - 1: self.edges.append(PMMEdge(current_node_id, current_node_id + 1, rth_x_cell_kw, 0.0, 'x_conn', self.cell_idx, self.stack_idx, self.module_idx).to_dict())
                if i < NUM_POINTS_Z - 1: self.edges.append(PMMEdge(current_node_id, current_node_id + NUM_POINTS_X, rth_z_cell_kw, 0.0, 'z_conn', self.cell_idx, self.stack_idx, self.module_idx).to_dict())
                if j < NUM_POINTS_X - 1 and i < NUM_POINTS_Z - 1: self.edges.append(PMMEdge(current_node_id, current_node_id + NUM_POINTS_X + 1, rth_diag_cell_kw, 0.0, 'diag_conn', self.cell_idx, self.stack_idx, self.module_idx).to_dict())
                if j > 0 and i < NUM_POINTS_Z - 1: self.edges.append(PMMEdge(current_node_id, current_node_id + NUM_POINTS_X - 1, rth_diag_cell_kw, 0.0, 'diag_conn', self.cell_idx, self.stack_idx, self.module_idx).to_dict())

        for i in range(self.num_points_tab_z):
            for j in range(self.num_points_tab_x):
                current_anode_id = self.idx_anode_start + i * self.num_points_tab_x + j
                current_cathode_id = self.idx_cathode_start + i * self.num_points_tab_x + j
                if j < self.num_points_tab_x - 1:
                    self.edges.append(PMMEdge(current_anode_id, current_anode_id + 1, rth_tab_x_anode_kw, R_EL_ANODE_OHM, 'anode_x_conn', self.cell_idx, self.stack_idx, self.module_idx).to_dict())
                    self.edges.append(PMMEdge(current_cathode_id, current_cathode_id + 1, rth_tab_x_cathode_kw, R_EL_CATHODE_OHM, 'cathode_x_conn', self.cell_idx, self.stack_idx, self.module_idx).to_dict())
                if i < self.num_points_tab_z - 1:
                    self.edges.append(PMMEdge(current_anode_id, current_anode_id + self.num_points_tab_x, rth_tab_z_anode_kw, R_EL_ANODE_OHM, 'anode_z_conn', self.cell_idx, self.stack_idx, self.module_idx).to_dict())
                    self.edges.append(PMMEdge(current_cathode_id, current_cathode_id + self.num_points_tab_x, rth_tab_z_cathode_kw, R_EL_CATHODE_OHM, 'cathode_z_conn', self.cell_idx, self.stack_idx, self.module_idx).to_dict())
                if j < self.num_points_tab_x - 1 and i < self.num_points_tab_z - 1:
                    self.edges.append(PMMEdge(current_anode_id, current_anode_id + self.num_points_tab_x + 1, rth_diag_anode_kw, R_EL_ANODE_OHM, 'anode_diag_conn', self.cell_idx, self.stack_idx, self.module_idx).to_dict())
                    self.edges.append(PMMEdge(current_cathode_id, current_cathode_id + self.num_points_tab_x + 1, rth_diag_cathode_kw, R_EL_CATHODE_OHM, 'cathode_diag_conn', self.cell_idx, self.stack_idx, self.module_idx).to_dict())
                if j > 0 and i < self.num_points_tab_z - 1:
                    self.edges.append(PMMEdge(current_anode_id, current_anode_id + self.num_points_tab_x - 1, rth_diag_anode_kw, R_EL_ANODE_OHM, 'anode_diag_conn', self.cell_idx, self.stack_idx, self.module_idx).to_dict())
                    self.edges.append(PMMEdge(current_cathode_id, current_cathode_id + self.num_points_tab_x - 1, rth_diag_cathode_kw, R_EL_CATHODE_OHM, 'cathode_diag_conn', self.cell_idx, self.stack_idx, self.module_idx).to_dict())

        self._create_interface_edges()
        self._add_edge_features()

    def _create_interface_edges(self):
        r_el_anode_segment = R_EL_ANODE_OHM / self.num_points_tab_z if self.num_points_tab_z > 0 else 0
        for i in range(self.num_points_tab_z):
            anode_tab_id = self.idx_anode_start + (i * self.num_points_tab_x) + (self.num_points_tab_x - 1)
            cell_node_id = self.start_idx_z * NUM_POINTS_X + i * NUM_POINTS_X
            self.edges.append(PMMEdge(anode_tab_id, cell_node_id, 0.1, r_el_anode_segment, 'anode_conn', self.cell_idx, self.stack_idx, self.module_idx).to_dict())
            if i > 0: self.edges.append(PMMEdge(anode_tab_id - self.num_points_tab_x, cell_node_id, 0.15, r_el_anode_segment * 1.5, 'anode_diag_interface', self.cell_idx, self.stack_idx, self.module_idx).to_dict())
            if i < self.num_points_tab_z - 1: self.edges.append(PMMEdge(anode_tab_id + self.num_points_tab_x, cell_node_id, 0.15, r_el_anode_segment * 1.5, 'anode_diag_interface', self.cell_idx, self.stack_idx, self.module_idx).to_dict())

        r_el_cathode_segment = R_EL_CATHODE_OHM / self.num_points_tab_z if self.num_points_tab_z > 0 else 0
        for i in range(self.num_points_tab_z):
            cathode_tab_id = self.idx_cathode_start + i * self.num_points_tab_x
            cell_node_id = self.start_idx_z * NUM_POINTS_X + i * NUM_POINTS_X + (NUM_POINTS_X - 1)
            self.edges.append(PMMEdge(cathode_tab_id, cell_node_id, 0.1, r_el_cathode_segment, 'cathode_conn', self.cell_idx, self.stack_idx, self.module_idx).to_dict())
            if i > 0: self.edges.append(PMMEdge(cathode_tab_id - self.num_points_tab_x, cell_node_id, 0.15, r_el_cathode_segment * 1.5, 'cathode_diag_interface', self.cell_idx, self.stack_idx, self.module_idx).to_dict())
            if i < self.num_points_tab_z - 1: self.edges.append(PMMEdge(cathode_tab_id + self.num_points_tab_x, cell_node_id, 0.15, r_el_cathode_segment * 1.5, 'cathode_diag_interface', self.cell_idx, self.stack_idx, self.module_idx).to_dict())

        for j in range(NUM_POINTS_X):
            cell_node_id_top = (NUM_POINTS_Z - 1) * NUM_POINTS_X + j
            gapfiller_top_id = self.idx_cell_end + j * 6
            cooling_plate_top_id = self.idx_cell_end + j * 6 + 1
            ambient_top_id = self.idx_cell_end + j * 6 + 2
            self.edges.append(PMMEdge(cell_node_id_top, gapfiller_top_id, 5.0, 0.0, 'interface_conn_top', self.cell_idx, self.stack_idx, self.module_idx).to_dict())
            self.edges.append(PMMEdge(gapfiller_top_id, cooling_plate_top_id, 5.0, 0.0, 'interface_conn_top', self.cell_idx, self.stack_idx, self.module_idx).to_dict())
            self.edges.append(PMMEdge(cooling_plate_top_id, ambient_top_id, 10.0, 0.0, 'interface_conn_top', self.cell_idx, self.stack_idx, self.module_idx).to_dict())
            if j < NUM_POINTS_X - 1:
                self.edges.append(PMMEdge(cell_node_id_top, gapfiller_top_id + 6, self.rth_diag_cell_gf, 0.0, 'interface_diag_conn_top', self.cell_idx, self.stack_idx, self.module_idx).to_dict())
                self.edges.append(PMMEdge(gapfiller_top_id, cooling_plate_top_id + 6, self.rth_diag_gf_cp, 0.0, 'interface_diag_conn_top', self.cell_idx, self.stack_idx, self.module_idx).to_dict())
                self.edges.append(PMMEdge(cooling_plate_top_id, ambient_top_id + 6, self.rth_diag_cp_amb, 0.0, 'interface_diag_conn_top', self.cell_idx, self.stack_idx, self.module_idx).to_dict())
                self.edges.append(PMMEdge(gapfiller_top_id, gapfiller_top_id + 6, self.rth_x_gapfiller_kw, 0.0, 'gapfiller_x_conn', self.cell_idx, self.stack_idx, self.module_idx).to_dict())
                self.edges.append(PMMEdge(cooling_plate_top_id, cooling_plate_top_id + 6, self.rth_x_cp_kw, 0.0, 'cp_x_conn', self.cell_idx, self.stack_idx, self.module_idx).to_dict())
                self.edges.append(PMMEdge(ambient_top_id, ambient_top_id + 6, self.rth_x_ambient_kw, 0.0, 'ambient_x_conn', self.cell_idx, self.stack_idx, self.module_idx).to_dict())
            if j > 0:
                self.edges.append(PMMEdge(cell_node_id_top, gapfiller_top_id - 6, self.rth_diag_cell_gf, 0.0, 'interface_diag_conn_top', self.cell_idx, self.stack_idx, self.module_idx).to_dict())
                self.edges.append(PMMEdge(gapfiller_top_id, cooling_plate_top_id - 6, self.rth_diag_gf_cp, 0.0, 'interface_diag_conn_top', self.cell_idx, self.stack_idx, self.module_idx).to_dict())
                self.edges.append(PMMEdge(cooling_plate_top_id, ambient_top_id - 6, self.rth_diag_cp_amb, 0.0, 'interface_diag_conn_top', self.cell_idx, self.stack_idx, self.module_idx).to_dict())
            
            cell_node_id_bottom = j
            gapfiller_bottom_id = self.idx_cell_end + j * 6 + 3
            cooling_plate_bottom_id = self.idx_cell_end + j * 6 + 4
            ambient_bottom_id = self.idx_cell_end + j * 6 + 5
            self.edges.append(PMMEdge(cell_node_id_bottom, gapfiller_bottom_id, 5.0, 0.0, 'interface_conn_bottom', self.cell_idx, self.stack_idx, self.module_idx).to_dict())
            self.edges.append(PMMEdge(gapfiller_bottom_id, cooling_plate_bottom_id, 5.0, 0.0, 'interface_conn_bottom', self.cell_idx, self.stack_idx, self.module_idx).to_dict())
            self.edges.append(PMMEdge(cooling_plate_bottom_id, ambient_bottom_id, 10.0, 0.0, 'interface_conn_bottom', self.cell_idx, self.stack_idx, self.module_idx).to_dict())
            if j < NUM_POINTS_X - 1:
                self.edges.append(PMMEdge(cell_node_id_bottom, gapfiller_bottom_id + 6, self.rth_diag_cell_gf, 0.0, 'interface_diag_conn_bottom', self.cell_idx, self.stack_idx, self.module_idx).to_dict())
                self.edges.append(PMMEdge(gapfiller_bottom_id, cooling_plate_bottom_id + 6, self.rth_diag_gf_cp, 0.0, 'interface_diag_conn_bottom', self.cell_idx, self.stack_idx, self.module_idx).to_dict())
                self.edges.append(PMMEdge(cooling_plate_bottom_id, ambient_bottom_id + 6, self.rth_diag_cp_amb, 0.0, 'interface_diag_conn_bottom', self.cell_idx, self.stack_idx, self.module_idx).to_dict())
                self.edges.append(PMMEdge(gapfiller_bottom_id, gapfiller_bottom_id + 6, self.rth_x_gapfiller_kw, 0.0, 'gapfiller_x_conn', self.cell_idx, self.stack_idx, self.module_idx).to_dict())
                self.edges.append(PMMEdge(cooling_plate_bottom_id, cooling_plate_bottom_id + 6, self.rth_x_cp_kw, 0.0, 'cp_x_conn', self.cell_idx, self.stack_idx, self.module_idx).to_dict())
                self.edges.append(PMMEdge(ambient_bottom_id, ambient_bottom_id + 6, self.rth_x_ambient_kw, 0.0, 'ambient_x_conn', self.cell_idx, self.stack_idx, self.module_idx).to_dict())
            if j > 0:
                self.edges.append(PMMEdge(cell_node_id_bottom, gapfiller_bottom_id - 6, self.rth_diag_cell_gf, 0.0, 'interface_diag_conn_bottom', self.cell_idx, self.stack_idx, self.module_idx).to_dict())
                self.edges.append(PMMEdge(gapfiller_bottom_id, cooling_plate_bottom_id - 6, self.rth_diag_gf_cp, 0.0, 'interface_diag_conn_bottom', self.cell_idx, self.stack_idx, self.module_idx).to_dict())
                self.edges.append(PMMEdge(cooling_plate_bottom_id, ambient_bottom_id - 6, self.rth_diag_cp_amb, 0.0, 'interface_diag_conn_bottom', self.cell_idx, self.stack_idx, self.module_idx).to_dict())

class GroundTruthPMMCell(BasePMMCell):
    def __init__(self, cell_idx: int, stack_idx: int, module_idx: int, standalone: bool = True):
        super().__init__(cell_idx, stack_idx, module_idx)
        self.component_ids = {}
        self.standalone = standalone

    def create_nodes(self):
        new_nodes = []
        cell_node_coords = []
        
        node_mass = CELL_MASS_KG / 9
        node_c_th = CELL_MASS_KG * CELL_SPECIFIC_HEAT_J_KGK / 9
        
        # Die Zellknoten werden jetzt mit den neuen, verschobenen Offsets aus config.py erstellt
        for z_pos in GT_CELL_NODE_Z_OFFSETS:
            for x_pos in GT_CELL_NODE_OFFSETS:
                new_nodes.append(PMMNode(self.node_id, 'cell', x_pos, z_pos, node_mass, node_c_th, self.cell_idx, self.stack_idx, self.module_idx).to_dict())
                cell_node_coords.append((x_pos, z_pos, self.node_id))
                self.node_id += 1
        
        # +++ KORREKTUR: Positionen der peripheren Knoten an das neue Koordinatensystem angepasst +++
        peripheral_nodes_spec = {
            # Anoden-Tab (0 bis X_TAB_LENGTH_MM), Mittelpunkt bei X_TAB_LENGTH_MM / 2
            'anode_tab': (X_TAB_LENGTH_MM / 2, CELL_WIDTH_Z_MM / 2),
            
            # Kathoden-Tab (nach der Zelle), Mittelpunkt bei X_TAB_LENGTH_MM + CELL_LENGTH_X_MM + X_TAB_LENGTH_MM / 2
            'cathode_tab': (X_TAB_LENGTH_MM + CELL_LENGTH_X_MM + X_TAB_LENGTH_MM / 2, CELL_WIDTH_Z_MM / 2),
            
            # Gapfiller, zentriert über dem Mittelpunkt des Zellkörpers
            'gapfiller_top': (X_TAB_LENGTH_MM + CELL_LENGTH_X_MM / 2, CELL_WIDTH_Z_MM + Z_GAPFILLER_OFFSET_MM),
            'gapfiller_bottom': (X_TAB_LENGTH_MM + CELL_LENGTH_X_MM / 2, -Z_GAPFILLER_OFFSET_MM),
        }
        
        if self.standalone:
            # Positionen für Standalone-Zelle ebenfalls anpassen
            center_x = X_TAB_LENGTH_MM + CELL_LENGTH_X_MM / 2
            peripheral_nodes_spec['cooling_plate_top'] = (center_x, CELL_WIDTH_Z_MM + Z_COOLING_PLATE_OFFSET_MM)
            peripheral_nodes_spec['cooling_plate_bottom'] = (center_x, -Z_COOLING_PLATE_OFFSET_MM)
            peripheral_nodes_spec['ambient_top'] = (center_x, CELL_WIDTH_Z_MM + Z_AMBIENT_OFFSET_MM)
            peripheral_nodes_spec['ambient_bottom'] = (center_x, -Z_AMBIENT_OFFSET_MM)

        for name, (x, z) in peripheral_nodes_spec.items():
            new_nodes.append(PMMNode(self.node_id, name, x, z, 0, 0, self.cell_idx, self.stack_idx, self.module_idx).to_dict())
            self.component_ids[name] = self.node_id
            self.node_id += 1
            
        self.nodes = new_nodes
        self.df_nodes = pd.DataFrame(self.nodes)
        self.component_ids['cell_coords'] = cell_node_coords

    def create_edges(self):
        cell_nodes_list = self.component_ids['cell_coords']
        
        # Intra-Zell-Kanten (bleibt unverändert)
        for i, (x1, z1, id1) in enumerate(cell_nodes_list):
            for j, (x2, z2, id2) in enumerate(cell_nodes_list):
                if i >= j: continue
                x1_idx, z1_idx = GT_CELL_NODE_OFFSETS.index(x1), GT_CELL_NODE_Z_OFFSETS.index(z1)
                x2_idx, z2_idx = GT_CELL_NODE_OFFSETS.index(x2), GT_CELL_NODE_Z_OFFSETS.index(z2)
                if abs(x1_idx - x2_idx) <= 1 and abs(z1_idx - z2_idx) <= 1 and (x1_idx != x2_idx or z1_idx != z2_idx):
                    edge_type = 'diag_conn' if x1 != x2 and z1 != z2 else ('x_conn' if x1 != x2 else 'z_conn')
                    self.edges.append(PMMEdge(id1, id2, 0, 0, edge_type, self.cell_idx, self.stack_idx, self.module_idx).to_dict())

        # Tab-Verbindungen (bleibt unverändert)
        anode_tab_id = self.component_ids['anode_tab']
        cathode_tab_id = self.component_ids['cathode_tab']
        for _, _, node_id in [n for n in cell_nodes_list if n[0] == GT_CELL_NODE_OFFSETS[0]]:
            self.edges.append(PMMEdge(node_id, anode_tab_id, 0, 0, 'tab_conn', self.cell_idx, self.stack_idx, self.module_idx).to_dict())
        for _, _, node_id in [n for n in cell_nodes_list if n[0] == GT_CELL_NODE_OFFSETS[2]]:
            self.edges.append(PMMEdge(node_id, cathode_tab_id, 0, 0, 'tab_conn', self.cell_idx, self.stack_idx, self.module_idx).to_dict())
        
        # Verbindungen für standalone-Zelle (bleibt unverändert)
        if self.standalone:
            top_chain = ['ambient_top', 'cooling_plate_top', 'gapfiller_top']
            bottom_chain = ['ambient_bottom', 'cooling_plate_bottom', 'gapfiller_bottom']
            for i in range(len(top_chain) - 1):
                self.edges.append(PMMEdge(self.component_ids[top_chain[i]], self.component_ids[top_chain[i+1]], 0, 0, 'z_conn', self.cell_idx, self.stack_idx, self.module_idx).to_dict())
                self.edges.append(PMMEdge(self.component_ids[bottom_chain[i]], self.component_ids[bottom_chain[i+1]], 0, 0, 'z_conn', self.cell_idx, self.stack_idx, self.module_idx).to_dict())

        # Vertikale Verbindungen zu den Gapfillern (bleibt unverändert)
        top_cell_mid_id = [id for x, z, id in cell_nodes_list if z == GT_CELL_NODE_Z_OFFSETS[2] and x == GT_CELL_NODE_OFFSETS[1]][0]
        bottom_cell_mid_id = [id for x, z, id in cell_nodes_list if z == GT_CELL_NODE_Z_OFFSETS[0] and x == GT_CELL_NODE_OFFSETS[1]][0]
        self.edges.append(PMMEdge(self.component_ids['gapfiller_top'], top_cell_mid_id, 0, 0, 'z_conn', self.cell_idx, self.stack_idx, self.module_idx).to_dict())
        self.edges.append(PMMEdge(self.component_ids['gapfiller_bottom'], bottom_cell_mid_id, 0, 0, 'z_conn', self.cell_idx, self.stack_idx, self.module_idx).to_dict())

        # --- KORREKTUR START: Hinzufügen der vier diagonalen Kanten ---
        # 1. Finde die IDs der vier Eckknoten und der Gapfiller
        gapfiller_top_id = self.component_ids['gapfiller_top']
        gapfiller_bottom_id = self.component_ids['gapfiller_bottom']

        # Finde die Koordinaten der Ecken aus der Konfiguration
        min_x, max_x = GT_CELL_NODE_OFFSETS[0], GT_CELL_NODE_OFFSETS[-1]
        min_z, max_z = GT_CELL_NODE_Z_OFFSETS[0], GT_CELL_NODE_Z_OFFSETS[-1]

        # Extrahiere die IDs der Eckknoten aus der Liste
        top_left_id = [id for x, z, id in cell_nodes_list if x == min_x and z == max_z][0]
        top_right_id = [id for x, z, id in cell_nodes_list if x == max_x and z == max_z][0]
        bottom_left_id = [id for x, z, id in cell_nodes_list if x == min_x and z == min_z][0]
        bottom_right_id = [id for x, z, id in cell_nodes_list if x == max_x and z == min_z][0]

        # 2. Erstelle die vier neuen diagonalen Kanten
        self.edges.append(PMMEdge(top_left_id, gapfiller_top_id, 0, 0, 'diag_conn', self.cell_idx, self.stack_idx, self.module_idx).to_dict())
        self.edges.append(PMMEdge(top_right_id, gapfiller_top_id, 0, 0, 'diag_conn', self.cell_idx, self.stack_idx, self.module_idx).to_dict())
        self.edges.append(PMMEdge(bottom_left_id, gapfiller_bottom_id, 0, 0, 'diag_conn', self.cell_idx, self.stack_idx, self.module_idx).to_dict())
        self.edges.append(PMMEdge(bottom_right_id, gapfiller_bottom_id, 0, 0, 'diag_conn', self.cell_idx, self.stack_idx, self.module_idx).to_dict())
        # --- KORREKTUR ENDE ---

        self._add_edge_features()

class PMMStack:
    """ Diese Klasse ist NUR für das Kombinieren von DetailedPMMCell-Objekten zuständig. """
    def __init__(self, cells: list, gap_mm: float):
        self.cells = cells
        self.gap_mm = gap_mm
        self.combined_nodes = None
        self.combined_edges = None

    def build(self):
        if not self.cells: return
        base_cell = self.cells[0]
        self.combined_nodes = base_cell.df_nodes.copy()
        self.combined_edges = base_cell.df_edges.copy()
        for next_cell in self.cells[1:]:
            print(f"Kombiniere mit Zelle {next_cell.cell_idx}...")
            self.combined_nodes, self.combined_edges = PMMStack._combine_graphs_from_dfs(
                self.combined_nodes, self.combined_edges, next_cell, self.gap_mm)
        self._ensure_final_structure()
        print("Stack erfolgreich erstellt.")

    def _ensure_final_structure(self):
        """ Stellt die korrekte und einheitliche Spaltenreihenfolge sicher. """
        final_node_columns = ['id', 'type', 'x_mm', 'z_mm', 'mass_kg', 'c_th_JK', 'cell_idx', 'stack_idx', 'module_idx']
        final_edge_columns = ['source', 'target', 'type', 'r_th_K_W', 'r_el_Ohm', 'source_type', 'target_type', 'dx_mm', 'dz_mm', 'length_mm', 'cell_idx', 'stack_idx', 'module_idx']
        
        # Fügt fehlende Spalten hinzu, falls sie nicht existieren
        for col in final_node_columns:
            if col not in self.combined_nodes.columns: self.combined_nodes[col] = np.nan
        for col in final_edge_columns:
            if col not in self.combined_edges.columns: self.combined_edges[col] = np.nan
            
        self.combined_nodes = self.combined_nodes[final_node_columns]
        self.combined_edges = self.combined_edges[final_edge_columns]

    @staticmethod
    def _combine_graphs(graph_a, graph_b, gap_mm=0.0):
        # --- DIES IST DIE 1:1 KOPIE DER KORREKTEN LOGIK AUS vis_stack.py ---
        df_nodes_a, df_edges_a = graph_a.df_nodes.copy(), graph_a.df_edges.copy()
        df_nodes_b, df_edges_b = graph_b.df_nodes.copy(), graph_b.df_edges.copy()

        # --- Variablendefinitionen für Knotengruppen (war die Fehlerursache) ---
        cathode_tabs_cell1 = df_nodes_a[df_nodes_a['type'] == 'cathode_tab']
        cooling_plate_top_nodes_c1 = df_nodes_a[df_nodes_a['type'] == 'cooling_plate_top']
        ambient_top_nodes_c1 = df_nodes_a[df_nodes_a['type'] == 'ambient_top']
        cooling_plate_bottom_nodes_c1 = df_nodes_a[df_nodes_a['type'] == 'cooling_plate_bottom']
        ambient_bottom_nodes_c1 = df_nodes_a[df_nodes_a['type'] == 'ambient_bottom']
        
        cooling_plate_top_nodes_c2 = df_nodes_b[df_nodes_b['type'] == 'cooling_plate_top']
        ambient_top_nodes_c2 = df_nodes_b[df_nodes_b['type'] == 'ambient_top']
        cooling_plate_bottom_nodes_c2 = df_nodes_b[df_nodes_b['type'] == 'cooling_plate_bottom']
        ambient_bottom_nodes_c2 = df_nodes_b[df_nodes_b['type'] == 'ambient_bottom']

        # Offsets berechnen
        x_offset = cathode_tabs_cell1['x_mm'].max() + X_TAB_LENGTH_MM + gap_mm
        id_offset = df_nodes_a['id'].max() + 1
        
        # Graph B verschieben
        df_nodes_b['x_mm'] += x_offset
        df_nodes_b['id'] += id_offset
        df_edges_b['source'] += id_offset
        df_edges_b['target'] += id_offset

        # DataFrames zusammenfügen
        combined_nodes = pd.concat([df_nodes_a, df_nodes_b], ignore_index=True)
        combined_edges = pd.concat([df_edges_a, df_edges_b], ignore_index=True)

        # Ab hier: Erstellung der Verbindungskanten, exakt wie im Originalskript
        connecting_edges = []
        cell_idx = (graph_a.cell_idx, graph_b.cell_idx)
        stack_idx = graph_a.stack_idx
        module_idx = graph_a.module_idx
        
        # 1) Tabs verbinden
        cathode_max_x = cathode_tabs_cell1['x_mm'].max()
        anode_min_x = df_nodes_b[df_nodes_b['type'] == 'anode_tab']['x_mm'].min()
        cathode_nodes_final = combined_nodes[(combined_nodes['type'] == 'cathode_tab') & np.isclose(combined_nodes['x_mm'], cathode_max_x)].sort_values(by='z_mm').reset_index(drop=True)
        anode_nodes_final = combined_nodes[(combined_nodes['type'] == 'anode_tab') & np.isclose(combined_nodes['x_mm'], anode_min_x)].sort_values(by='z_mm').reset_index(drop=True)
        
        length_min = min(len(cathode_nodes_final), len(anode_nodes_final))
        for i in range(length_min):
            source_id, target_id = int(cathode_nodes_final.loc[i, 'id']), int(anode_nodes_final.loc[i, 'id'])
            connecting_edges.append(PMMEdge(source_id, target_id, 0.1, 0.0001, 'inter_cell_conn_x', cell_idx, stack_idx, module_idx).to_dict())
            if i < length_min - 1: connecting_edges.append(PMMEdge(source_id, int(anode_nodes_final.loc[i + 1, 'id']), 0.15, 0.00015, 'inter_cell_conn_diag', cell_idx, stack_idx, module_idx).to_dict())
            if i > 0: connecting_edges.append(PMMEdge(source_id, int(anode_nodes_final.loc[i - 1, 'id']), 0.15, 0.00015, 'inter_cell_conn_diag', cell_idx, stack_idx, module_idx).to_dict())

        # 2) Gleiche externe Layer verbinden (z.B. Kühlplatte zu Kühlplatte)
        for layer, nodes1, nodes2 in [
            ('cooling_plate_top', cooling_plate_top_nodes_c1, cooling_plate_top_nodes_c2),
            ('ambient_top', ambient_top_nodes_c1, ambient_top_nodes_c2),
            ('cooling_plate_bottom', cooling_plate_bottom_nodes_c1, cooling_plate_bottom_nodes_c2),
            ('ambient_bottom', ambient_bottom_nodes_c1, ambient_bottom_nodes_c2)
        ]:
            if nodes1.empty or nodes2.empty: continue
            
            source_nodes = combined_nodes[(combined_nodes['type'] == layer) & np.isclose(combined_nodes['x_mm'], nodes1['x_mm'].max())].sort_values(by='z_mm').reset_index(drop=True)
            target_nodes = combined_nodes[(combined_nodes['type'] == layer) & np.isclose(combined_nodes['x_mm'], nodes2['x_mm'].min() + x_offset)].sort_values(by='z_mm').reset_index(drop=True)
            
            if len(source_nodes) != len(target_nodes): continue
            for i in range(len(source_nodes)):
                s_id, t_id = int(source_nodes.loc[i, 'id']), int(target_nodes.loc[i, 'id'])
                r_th = getattr(graph_a, 'rth_x_cp_kw', 0) if 'cooling' in layer else getattr(graph_a, 'rth_x_ambient_kw', 0)
                connecting_edges.append(PMMEdge(s_id, t_id, r_th, 0.0, f'inter_{layer}_x', cell_idx, stack_idx, module_idx).to_dict())
                if i < len(source_nodes) - 1: connecting_edges.append(PMMEdge(s_id, int(target_nodes.loc[i + 1, 'id']), r_th * 1.5, 0.0, f'inter_{layer}_diag', cell_idx, stack_idx, module_idx).to_dict())
                if i > 0: connecting_edges.append(PMMEdge(s_id, int(target_nodes.loc[i - 1, 'id']), r_th * 1.5, 0.0, f'inter_{layer}_diag', cell_idx, stack_idx, module_idx).to_dict())
        
        # 3) Verschiedene externe Layer verbinden (Kühlplatte <-> Ambient im Spalt)
        # Top: Kühlplatte von Zelle A -> Ambient von Zelle B
        cp_top_nodes_c1_last_col = combined_nodes[(combined_nodes['type'] == 'cooling_plate_top') & (np.isclose(combined_nodes['x_mm'], cooling_plate_top_nodes_c1['x_mm'].max()))].sort_values(by='z_mm').reset_index(drop=True)
        amb_top_nodes_c2_first_col = combined_nodes[(combined_nodes['type'] == 'ambient_top') & (np.isclose(combined_nodes['x_mm'], ambient_top_nodes_c2['x_mm'].min() + x_offset))].sort_values(by='z_mm').reset_index(drop=True)

        if len(cp_top_nodes_c1_last_col) == len(amb_top_nodes_c2_first_col):
            for i in range(len(cp_top_nodes_c1_last_col)):
                source_id, target_id = int(cp_top_nodes_c1_last_col.loc[i, 'id']), int(amb_top_nodes_c2_first_col.loc[i, 'id'])
                connecting_edges.append(PMMEdge(source_id, target_id, 5.0, 0.0, 'inter_cooling_plate_ambient_x', cell_idx, stack_idx, module_idx).to_dict())
                if i < len(cp_top_nodes_c1_last_col) - 1: connecting_edges.append(PMMEdge(source_id, int(amb_top_nodes_c2_first_col.loc[i+1, 'id']), 7.5, 0.0, 'inter_cooling_plate_ambient_diag', cell_idx, stack_idx, module_idx).to_dict())
                if i > 0: connecting_edges.append(PMMEdge(source_id, int(amb_top_nodes_c2_first_col.loc[i-1, 'id']), 7.5, 0.0, 'inter_cooling_plate_ambient_diag', cell_idx, stack_idx, module_idx).to_dict())

        # Bottom: Kühlplatte von Zelle A -> Ambient von Zelle B
        cp_bottom_nodes_c1_last_col = combined_nodes[(combined_nodes['type'] == 'cooling_plate_bottom') & (np.isclose(combined_nodes['x_mm'], cooling_plate_bottom_nodes_c1['x_mm'].max()))].sort_values(by='z_mm').reset_index(drop=True)
        amb_bottom_nodes_c2_first_col = combined_nodes[(combined_nodes['type'] == 'ambient_bottom') & (np.isclose(combined_nodes['x_mm'], ambient_bottom_nodes_c2['x_mm'].min() + x_offset))].sort_values(by='z_mm').reset_index(drop=True)

        if len(cp_bottom_nodes_c1_last_col) == len(amb_bottom_nodes_c2_first_col):
            for i in range(len(cp_bottom_nodes_c1_last_col)):
                source_id, target_id = int(cp_bottom_nodes_c1_last_col.loc[i, 'id']), int(amb_bottom_nodes_c2_first_col.loc[i, 'id'])
                connecting_edges.append(PMMEdge(source_id, target_id, 5.0, 0.0, 'inter_cooling_plate_ambient_x', cell_idx, stack_idx, module_idx).to_dict())
                if i < len(cp_bottom_nodes_c1_last_col) - 1: connecting_edges.append(PMMEdge(source_id, int(amb_bottom_nodes_c2_first_col.loc[i+1, 'id']), 7.5, 0.0, 'inter_cooling_plate_ambient_diag', cell_idx, stack_idx, module_idx).to_dict())
                if i > 0: connecting_edges.append(PMMEdge(source_id, int(amb_bottom_nodes_c2_first_col.loc[i-1, 'id']), 7.5, 0.0, 'inter_cooling_plate_ambient_diag', cell_idx, stack_idx, module_idx).to_dict())

        # 4) Umgekehrte Verbindungen: Ambient <-> Kühlplatte
        # Top: Ambient von Zelle A -> Kühlplatte von Zelle B
        amb_top_nodes_c1_last_col = combined_nodes[(combined_nodes['type'] == 'ambient_top') & (np.isclose(combined_nodes['x_mm'], ambient_top_nodes_c1['x_mm'].max()))].sort_values(by='z_mm').reset_index(drop=True)
        cp_top_nodes_c2_first_col = combined_nodes[(combined_nodes['type'] == 'cooling_plate_top') & (np.isclose(combined_nodes['x_mm'], cooling_plate_top_nodes_c2['x_mm'].min() + x_offset))].sort_values(by='z_mm').reset_index(drop=True)
        if len(amb_top_nodes_c1_last_col) == len(cp_top_nodes_c2_first_col):
            for i in range(len(amb_top_nodes_c1_last_col)):
                source_id, target_id = int(amb_top_nodes_c1_last_col.loc[i, 'id']), int(cp_top_nodes_c2_first_col.loc[i, 'id'])
                connecting_edges.append(PMMEdge(source_id, target_id, 5.0, 0.0, 'inter_ambient_cooling_plate_x', cell_idx, stack_idx, module_idx).to_dict())
                if i < len(amb_top_nodes_c1_last_col) - 1: connecting_edges.append(PMMEdge(source_id, int(cp_top_nodes_c2_first_col.loc[i+1, 'id']), 7.5, 0.0, 'inter_ambient_cooling_plate_diag', cell_idx, stack_idx, module_idx).to_dict())
                if i > 0: connecting_edges.append(PMMEdge(source_id, int(cp_top_nodes_c2_first_col.loc[i-1, 'id']), 7.5, 0.0, 'inter_ambient_cooling_plate_diag', cell_idx, stack_idx, module_idx).to_dict())

        # Bottom: Ambient von Zelle A -> Kühlplatte von Zelle B
        amb_bottom_nodes_c1_last_col = combined_nodes[(combined_nodes['type'] == 'ambient_bottom') & (np.isclose(combined_nodes['x_mm'], ambient_bottom_nodes_c1['x_mm'].max()))].sort_values(by='z_mm').reset_index(drop=True)
        cp_bottom_nodes_c2_first_col = combined_nodes[(combined_nodes['type'] == 'cooling_plate_bottom') & (np.isclose(combined_nodes['x_mm'], cooling_plate_bottom_nodes_c2['x_mm'].min() + x_offset))].sort_values(by='z_mm').reset_index(drop=True)
        if len(amb_bottom_nodes_c1_last_col) == len(cp_bottom_nodes_c2_first_col):
            for i in range(len(amb_bottom_nodes_c1_last_col)):
                source_id, target_id = int(amb_bottom_nodes_c1_last_col.loc[i, 'id']), int(cp_bottom_nodes_c2_first_col.loc[i, 'id'])
                connecting_edges.append(PMMEdge(source_id, target_id, 5.0, 0.0, 'inter_ambient_cooling_plate_x', cell_idx, stack_idx, module_idx).to_dict())
                if i < len(amb_bottom_nodes_c1_last_col) - 1: connecting_edges.append(PMMEdge(source_id, int(cp_bottom_nodes_c2_first_col.loc[i+1, 'id']), 7.5, 0.0, 'inter_ambient_cooling_plate_diag', cell_idx, stack_idx, module_idx).to_dict())
                if i > 0: connecting_edges.append(PMMEdge(source_id, int(cp_bottom_nodes_c2_first_col.loc[i-1, 'id']), 7.5, 0.0, 'inter_ambient_cooling_plate_diag', cell_idx, stack_idx, module_idx).to_dict())

        if connecting_edges:
            new_edges_df = pd.DataFrame(connecting_edges)
            combined_edges = pd.concat([combined_edges, new_edges_df], ignore_index=True)
            
        PMMStack._add_all_edge_features(combined_edges, combined_nodes)
        return combined_nodes, combined_edges
    
    @staticmethod
    def _add_all_edge_features(combined_edges, combined_nodes):
        node_dict = combined_nodes.set_index('id').to_dict('index')
        source_types, target_types, dx_list, dz_list, length_list = [], [], [], [], []
        
        for col in ['source_type', 'target_type', 'dx_mm', 'dz_mm', 'length_mm']:
            if col not in combined_edges.columns:
                combined_edges[col] = np.nan
        
        for index, edge in combined_edges.iterrows():
            src_node = node_dict.get(int(edge['source']))
            tgt_node = node_dict.get(int(edge['target']))
            
            if src_node and tgt_node:
                combined_edges.loc[index, 'source_type'] = src_node['type']
                combined_edges.loc[index, 'target_type'] = tgt_node['type']
                dx = tgt_node['x_mm'] - src_node['x_mm']
                dz = tgt_node['z_mm'] - src_node['z_mm']
                combined_edges.loc[index, 'dx_mm'] = dx
                combined_edges.loc[index, 'dz_mm'] = dz
                combined_edges.loc[index, 'length_mm'] = np.sqrt(dx**2 + dz**2)

    @staticmethod
    def _combine_graphs_from_dfs(nodes_acc_df, edges_acc_df, next_cell, gap_mm=0.0):
        """ 
        Hilfsfunktion, die aus akkumulierten DataFrames einen temporären Graphen erstellt.
        Diese Version kann sowohl mit Integer- als auch mit Tupel-cell_idx umgehen.
        """
        if isinstance(next_cell.cell_idx, tuple):
            # Fall 1: Es ist ein Tupel, z.B. (2, 1) -> entpacken und berechnen
            current_cell_id, current_stack_id = next_cell.cell_idx
            temp_graph_idx = (current_cell_id - 1, current_stack_id)
            temp_stack_idx = current_stack_id
        else:
            # Fall 2: Es ist ein Integer, z.B. 2 (für normalen Stack) -> einfache Subtraktion
            temp_graph_idx = next_cell.cell_idx - 1
            temp_stack_idx = next_cell.stack_idx
        
        # KORREKTUR: stack_idx wird jetzt übergeben
        graph_a_temp = BasePMMCell(cell_idx=temp_graph_idx, stack_idx=temp_stack_idx, module_idx=next_cell.module_idx)

        graph_a_temp.df_nodes = nodes_acc_df.copy()
        graph_a_temp.df_edges = edges_acc_df.copy()
        
        graph_a_temp.rth_x_cp_kw = getattr(next_cell, 'rth_x_cp_kw', 0)
        graph_a_temp.rth_x_ambient_kw = getattr(next_cell, 'rth_x_ambient_kw', 0)
        
        combined_nodes, combined_edges = PMMStack._combine_graphs(graph_a_temp, next_cell, gap_mm)
        return combined_nodes, combined_edges
        
# =========================================
# MODUL-KLASSE
# =========================================
class PMMModule:
    """
    Definiert ein MODUL aus mehreren Stacks. Ihre Aufgabe ist es,
    PMMStack-Objekte zu kombinieren und die Verbindungen zwischen ihnen
    sowie die finalen Busbar-Anschlüsse zu erstellen.
    """
    def __init__(self, stacks: list, gap_mm_stack: float, module_idx: int):
        self.stacks = stacks
        self.gap_mm_stack = gap_mm_stack
        self.module_idx = module_idx
        self.nodes = None
        self.edges = None

    def build(self):
        """ Baut das gesamte Modul aus den übergebenen Stacks. """
        if not self.stacks: return
        self._arrange_stacks()
        self._create_module_connectors()
        self._create_inter_stack_edges()
        print("Modul erfolgreich erstellt.")

    def _arrange_stacks(self):
        """ Reiht die Stacks räumlich aneinander und passt IDs an. """
        all_nodes_list, all_edges_list, last_x_max = [], [], 0
        for i, stack in enumerate(self.stacks):
            nodes, edges = stack.combined_nodes.copy(), stack.combined_edges.copy()
            if i > 0:
                id_offset = all_nodes_list[-1]['id'].max() + 1
                x_offset = last_x_max + self.gap_mm_stack
                nodes['x_mm'] += x_offset
                nodes['id'] += id_offset
                edges['source'] += id_offset
                edges['target'] += id_offset
            all_nodes_list.append(nodes)
            all_edges_list.append(edges)
            last_x_max = nodes['x_mm'].max()
        self.nodes = pd.concat(all_nodes_list, ignore_index=True)
        self.edges = pd.concat(all_edges_list, ignore_index=True)

    def _create_module_connectors(self):
        """ Erstellt die Busbar- und Stackverbinder-Knoten. """
        new_nodes = []
        current_id = self.nodes['id'].max() + 1
        num_cells_per_stack = self.stacks[0].combined_nodes['cell_idx'].apply(lambda x: x if isinstance(x, int) else None).max()

        # Plus-Busbar (vor dem ersten Stack)
        anode_tab_s1c1 = self.nodes[(self.nodes['stack_idx'] == 1) & (self.nodes['cell_idx'] == 1) & (self.nodes['type'] == 'anode_tab')]
        busbar_plus_x = anode_tab_s1c1['x_mm'].mean() - 50
        busbar_plus_z = anode_tab_s1c1['z_mm'].mean()
        new_nodes.append(PMMNode(current_id, 'busbar_plus', busbar_plus_x, busbar_plus_z, BUSBAR_MASS_KG, BUSBAR_CP_J_KGK, 0, 0, self.module_idx).to_dict())
        current_id += 1
        
        # Stackverbinder (zwischen den Stacks)
        for i in range(len(self.stacks) - 1):
            cathode_tab = self.nodes[(self.nodes['stack_idx'] == i + 1) & (self.nodes['cell_idx'] == num_cells_per_stack) & (self.nodes['type'] == 'cathode_tab')]
            anode_tab = self.nodes[(self.nodes['stack_idx'] == i + 2) & (self.nodes['cell_idx'] == 1) & (self.nodes['type'] == 'anode_tab')]
            verbinder_x = (cathode_tab['x_mm'].mean() + anode_tab['x_mm'].mean()) / 2
            verbinder_z = cathode_tab['z_mm'].mean()
            new_nodes.append(PMMNode(current_id, 'stack_connector', verbinder_x, verbinder_z, STACK_CONNECTOR_MASS_KG, STACK_CONNECTOR_CP_J_KGK, 0, 0, self.module_idx).to_dict())
            current_id += 1

        # Minus-Busbar (nach dem letzten Stack)
        cathode_tab_s_last = self.nodes[(self.nodes['stack_idx'] == len(self.stacks)) & (self.nodes['cell_idx'] == num_cells_per_stack) & (self.nodes['type'] == 'cathode_tab')]
        busbar_minus_x = cathode_tab_s_last['x_mm'].mean() + 50
        busbar_minus_z = cathode_tab_s_last['z_mm'].mean()
        new_nodes.append(PMMNode(current_id, 'busbar_minus', busbar_minus_x, busbar_minus_z, BUSBAR_MASS_KG, BUSBAR_CP_J_KGK, 0, 0, self.module_idx).to_dict())
        
        self.nodes = pd.concat([self.nodes, pd.DataFrame(new_nodes)], ignore_index=True)

    def _create_inter_stack_edges(self):
        """ Erstellt alle Kanten zwischen den Stacks und zu den neuen Konnektoren. """
        new_edges = []
        
        num_cells_per_stack = self.stacks[0].combined_nodes['cell_idx'].apply(
            lambda x: x if isinstance(x, int) else (x[0] if isinstance(x, tuple) else None)
        ).max()
        
        # 1. Kanten zu den Busbars (Diese Logik ist bereits korrekt)
        plus_busbar_id = self.nodes[self.nodes['type'] == 'busbar_plus']['id'].iloc[0]
        anode_tab_s1c1 = self.nodes[(self.nodes['stack_idx'] == 1) & (self.nodes['cell_idx'] == 1) & (self.nodes['type'] == 'anode_tab')]
        first_anode_nodes = anode_tab_s1c1[np.isclose(anode_tab_s1c1['x_mm'], anode_tab_s1c1['x_mm'].min())]
        for _, row in first_anode_nodes.iterrows():
            new_edges.append(PMMEdge(plus_busbar_id, int(row['id']), 0, 0, 'busbar_to_anode', (0, 1), (0, 1), self.module_idx).to_dict())
        
        minus_busbar_id = self.nodes[self.nodes['type'] == 'busbar_minus']['id'].iloc[0]
        cathode_tab_s_last = self.nodes[(self.nodes['stack_idx'] == len(self.stacks)) & (self.nodes['cell_idx'] == num_cells_per_stack) & (self.nodes['type'] == 'cathode_tab')]
        last_cathode_nodes = cathode_tab_s_last[np.isclose(cathode_tab_s_last['x_mm'], cathode_tab_s_last['x_mm'].max())]
        for _, row in last_cathode_nodes.iterrows():
            new_edges.append(PMMEdge(int(row['id']), minus_busbar_id, 0, 0, 'cathode_to_busbar', (num_cells_per_stack, 0), (len(self.stacks), 0), self.module_idx).to_dict())
            
        # --- KORREKTUR HIER ---
        # 2. Kanten zu den Stackverbindern (NUR ZU DEN GRENZKNOTEN)
        for i in range(len(self.stacks) - 1):
            stack_a_idx, stack_b_idx = i + 1, i + 2
            
            stack_a_max_x = self.nodes[self.nodes['stack_idx'] == stack_a_idx]['x_mm'].max()
            stack_b_min_x = self.nodes[self.nodes['stack_idx'] == stack_b_idx]['x_mm'].min()
            connector = self.nodes[(self.nodes['type'] == 'stack_connector') & (self.nodes['x_mm'] > stack_a_max_x) & (self.nodes['x_mm'] < stack_b_min_x)]
            connector_id = connector['id'].iloc[0]
            
            # Wähle NUR die letzte Reihe der Kathoden-Tabs von Stack A aus
            cathodes_a = self.nodes[(self.nodes['stack_idx'] == stack_a_idx) & (self.nodes['cell_idx'] == num_cells_per_stack) & (self.nodes['type'] == 'cathode_tab')]
            cathodes_to_connect = cathodes_a[np.isclose(cathodes_a['x_mm'], cathodes_a['x_mm'].max())]
            for _, row in cathodes_to_connect.iterrows():
                new_edges.append(PMMEdge(int(row['id']), connector_id, 0, 0, 'cathode_to_connector', (num_cells_per_stack, 0), (stack_a_idx, 0), self.module_idx).to_dict())

            # Wähle NUR die erste Reihe der Anoden-Tabs von Stack B aus
            anodes_b = self.nodes[(self.nodes['stack_idx'] == stack_b_idx) & (self.nodes['cell_idx'] == 1) & (self.nodes['type'] == 'anode_tab')]
            anodes_to_connect = anodes_b[np.isclose(anodes_b['x_mm'], anodes_b['x_mm'].min())]
            for _, row in anodes_to_connect.iterrows():
                new_edges.append(PMMEdge(connector_id, int(row['id']), 0, 0, 'connector_to_anode', (0, 1), (0, stack_b_idx), self.module_idx).to_dict())
        # --- ENDE DER KORREKTUR ---

        # 3. Kanten zwischen den externen Layern (Deine korrekte Logik ist hier integriert)
        for i in range(len(self.stacks) - 1):
            stack_a_idx, stack_b_idx = i + 1, i + 2
            nodes_last_cell_of_a = self.nodes[(self.nodes['stack_idx'] == stack_a_idx) & (self.nodes['cell_idx'] == num_cells_per_stack)]
            nodes_first_cell_of_b = self.nodes[(self.nodes['stack_idx'] == stack_b_idx) & (self.nodes['cell_idx'] == 1)]
            
            for layer in ['cooling_plate_top', 'ambient_top', 'cooling_plate_bottom', 'ambient_bottom']:
                all_source_layer_nodes = nodes_last_cell_of_a[nodes_last_cell_of_a['type'] == layer]
                all_target_layer_nodes = nodes_first_cell_of_b[nodes_first_cell_of_b['type'] == layer]
                if all_source_layer_nodes.empty or all_target_layer_nodes.empty: continue
                
                source_node = all_source_layer_nodes.loc[all_source_layer_nodes['x_mm'].idxmax()]
                target_node = all_target_layer_nodes.loc[all_target_layer_nodes['x_mm'].idxmin()]
                s_id, t_id = int(source_node['id']), int(target_node['id'])
                new_edges.append(PMMEdge(s_id, t_id, 0, 0, f'inter_stack_{layer}_x', (num_cells_per_stack, 1), (stack_a_idx, stack_b_idx), self.module_idx).to_dict())

            # Diagonale Verbindungen zwischen unterschiedlichen Layern
            cp_top_a = nodes_last_cell_of_a[nodes_last_cell_of_a['type'] == 'cooling_plate_top'].loc[nodes_last_cell_of_a[nodes_last_cell_of_a['type'] == 'cooling_plate_top']['x_mm'].idxmax()]
            amb_top_a = nodes_last_cell_of_a[nodes_last_cell_of_a['type'] == 'ambient_top'].loc[nodes_last_cell_of_a[nodes_last_cell_of_a['type'] == 'ambient_top']['x_mm'].idxmax()]
            cp_bottom_a = nodes_last_cell_of_a[nodes_last_cell_of_a['type'] == 'cooling_plate_bottom'].loc[nodes_last_cell_of_a[nodes_last_cell_of_a['type'] == 'cooling_plate_bottom']['x_mm'].idxmax()]
            amb_bottom_a = nodes_last_cell_of_a[nodes_last_cell_of_a['type'] == 'ambient_bottom'].loc[nodes_last_cell_of_a[nodes_last_cell_of_a['type'] == 'ambient_bottom']['x_mm'].idxmax()]

            cp_top_b = nodes_first_cell_of_b[nodes_first_cell_of_b['type'] == 'cooling_plate_top'].loc[nodes_first_cell_of_b[nodes_first_cell_of_b['type'] == 'cooling_plate_top']['x_mm'].idxmin()]
            amb_top_b = nodes_first_cell_of_b[nodes_first_cell_of_b['type'] == 'ambient_top'].loc[nodes_first_cell_of_b[nodes_first_cell_of_b['type'] == 'ambient_top']['x_mm'].idxmin()]
            cp_bottom_b = nodes_first_cell_of_b[nodes_first_cell_of_b['type'] == 'cooling_plate_bottom'].loc[nodes_first_cell_of_b[nodes_first_cell_of_b['type'] == 'cooling_plate_bottom']['x_mm'].idxmin()]
            amb_bottom_b = nodes_first_cell_of_b[nodes_first_cell_of_b['type'] == 'ambient_bottom'].loc[nodes_first_cell_of_b[nodes_first_cell_of_b['type'] == 'ambient_bottom']['x_mm'].idxmin()]

            new_edges.append(PMMEdge(int(cp_top_a['id']), int(amb_top_b['id']), 0, 0, 'inter_stack_cp_amb_diag', (num_cells_per_stack, 1), (stack_a_idx, stack_b_idx), self.module_idx).to_dict())
            new_edges.append(PMMEdge(int(cp_bottom_a['id']), int(amb_bottom_b['id']), 0, 0, 'inter_stack_cp_amb_diag', (num_cells_per_stack, 1), (stack_a_idx, stack_b_idx), self.module_idx).to_dict())
            new_edges.append(PMMEdge(int(amb_top_a['id']), int(cp_top_b['id']), 0, 0, 'inter_stack_amb_cp_diag', (num_cells_per_stack, 1), (stack_a_idx, stack_b_idx), self.module_idx).to_dict())
            new_edges.append(PMMEdge(int(amb_bottom_a['id']), int(cp_bottom_b['id']), 0, 0, 'inter_stack_amb_cp_diag', (num_cells_per_stack, 1), (stack_a_idx, stack_b_idx), self.module_idx).to_dict())
        
        self.edges = pd.concat([self.edges, pd.DataFrame(new_edges)], ignore_index=True)

class PMMBatteryPack:
    """
    Definiert ein komplettes Batteriepack aus mehreren Modulen.
    Diese Klasse ist die höchste Ebene der Hierarchie.
    """
    def __init__(self, modules: list, gap_mm_module: float):
        self.modules = modules
        self.gap_mm_module = gap_mm_module
        self.nodes = None
        self.edges = None

    def build(self):
        """ Baut das gesamte Pack aus den übergebenen Modulen. """
        if not self.modules: return
        self._arrange_modules()
        self._create_inter_module_connections()
        print("Batteriepack erfolgreich erstellt.")

    def _arrange_modules(self):
        """ Reiht die Module räumlich aneinander und passt IDs an. """
        all_nodes_list = []
        all_edges_list = []
        last_x_max = 0

        for i, module in enumerate(self.modules):
            nodes = module.nodes.copy()
            edges = module.edges.copy()
            
            if i > 0:
                id_offset = all_nodes_list[-1]['id'].max() + 1
                x_offset = last_x_max + self.gap_mm_module

                nodes['x_mm'] += x_offset
                nodes['id'] += id_offset
                edges['source'] += id_offset
                edges['target'] += id_offset
            
            all_nodes_list.append(nodes)
            all_edges_list.append(edges)
            last_x_max = nodes['x_mm'].max()

        self.nodes = pd.concat(all_nodes_list, ignore_index=True)
        self.edges = pd.concat(all_edges_list, ignore_index=True)

    def _create_inter_module_connections(self):
        """ Erstellt die 9 Verbindungskanten zwischen den Modulen. """
        new_edges = []
        
        for i in range(len(self.modules) - 1):
            module_a_idx, module_b_idx = i + 1, i + 2
            
            nodes_a = self.nodes[self.nodes['module_idx'] == module_a_idx]
            nodes_b = self.nodes[self.nodes['module_idx'] == module_b_idx]

            # 1. Busbar-Verbindung (1 Kante)
            busbar_minus_a = nodes_a[nodes_a['type'] == 'busbar_minus'].iloc[0]
            busbar_plus_b = nodes_b[nodes_b['type'] == 'busbar_plus'].iloc[0]
            new_edges.append(PMMEdge(int(busbar_minus_a['id']), int(busbar_plus_b['id']), 0, 0, 'inter_module_busbar', 0, 0, (module_a_idx, module_b_idx)).to_dict())

            # 2. Externe Layer Verbindungen (insgesamt 8 Kanten)
            
            # Horizontale Verbindungen (4 Kanten)
            for layer in ['cooling_plate_top', 'ambient_top', 'cooling_plate_bottom', 'ambient_bottom']:
                source_node = nodes_a[nodes_a['type'] == layer].loc[nodes_a[nodes_a['type'] == layer]['x_mm'].idxmax()]
                target_node = nodes_b[nodes_b['type'] == layer].loc[nodes_b[nodes_b['type'] == layer]['x_mm'].idxmin()]
                new_edges.append(PMMEdge(int(source_node['id']), int(target_node['id']), 0, 0, f'inter_module_{layer}_x', 0, 0, (module_a_idx, module_b_idx)).to_dict())
            
            # Finde die relevanten Endknoten für die diagonalen Verbindungen
            cp_top_a = nodes_a[nodes_a['type'] == 'cooling_plate_top'].loc[nodes_a[nodes_a['type'] == 'cooling_plate_top']['x_mm'].idxmax()]
            amb_top_a = nodes_a[nodes_a['type'] == 'ambient_top'].loc[nodes_a[nodes_a['type'] == 'ambient_top']['x_mm'].idxmax()]
            cp_bottom_a = nodes_a[nodes_a['type'] == 'cooling_plate_bottom'].loc[nodes_a[nodes_a['type'] == 'cooling_plate_bottom']['x_mm'].idxmax()]
            amb_bottom_a = nodes_a[nodes_a['type'] == 'ambient_bottom'].loc[nodes_a[nodes_a['type'] == 'ambient_bottom']['x_mm'].idxmax()]

            cp_top_b = nodes_b[nodes_b['type'] == 'cooling_plate_top'].loc[nodes_b[nodes_b['type'] == 'cooling_plate_top']['x_mm'].idxmin()]
            amb_top_b = nodes_b[nodes_b['type'] == 'ambient_top'].loc[nodes_b[nodes_b['type'] == 'ambient_top']['x_mm'].idxmin()]
            cp_bottom_b = nodes_b[nodes_b['type'] == 'cooling_plate_bottom'].loc[nodes_b[nodes_b['type'] == 'cooling_plate_bottom']['x_mm'].idxmin()]
            amb_bottom_b = nodes_b[nodes_b['type'] == 'ambient_bottom'].loc[nodes_b[nodes_b['type'] == 'ambient_bottom']['x_mm'].idxmin()]

            # Erstelle die 4 diagonalen Kanten
            # cp_a -> amb_b
            new_edges.append(PMMEdge(int(cp_top_a['id']), int(amb_top_b['id']), 0, 0, 'inter_module_cp_amb_diag', 0, 0, (module_a_idx, module_b_idx)).to_dict())
            new_edges.append(PMMEdge(int(cp_bottom_a['id']), int(amb_bottom_b['id']), 0, 0, 'inter_module_cp_amb_diag', 0, 0, (module_a_idx, module_b_idx)).to_dict())
            # amb_a -> cp_b
            new_edges.append(PMMEdge(int(amb_top_a['id']), int(cp_top_b['id']), 0, 0, 'inter_module_amb_cp_diag', 0, 0, (module_a_idx, module_b_idx)).to_dict())
            new_edges.append(PMMEdge(int(amb_bottom_a['id']), int(cp_bottom_b['id']), 0, 0, 'inter_module_amb_cp_diag', 0, 0, (module_a_idx, module_b_idx)).to_dict())
            # --- ENDE DER KORREKTUR ---

        self.edges = pd.concat([self.edges, pd.DataFrame(new_edges)], ignore_index=True)