# -*- coding: utf-8 -*-
"""
Created on Sat Jan 17 01:01:04 2026

@author: vinsent825
"""


import networkx as nx
from pyvis.network import Network
import json
import os
from typing import List, Dict, Tuple, Any

# =============================================================================
# SECTION 1: Upstream Data Ingestion (SBERT Output)
# =============================================================================

def load_sbert_output() -> Dict[str, Any]:
    """
    Simulates receiving the final fix recommendation from the SBERT layer.
    """
    return {
        "event_id": "FT_20251215_001",
        "root_cause_analysis": {
            "defect": "Via3_high_resistance",
            "mechanism": "CMP non-uniformity -> Via Resistance -> Timing Fail"
        },
        "fix_recommendation": {
            "source_case": "FT_20250820_089",
            "actions": [
                "Reduce Downforce: 4.2 psi -> 3.8 psi",
                "Reduce Slurry Flow: 210 ml/min -> 195 ml/min"
            ]
        }
    }

# =============================================================================
# SECTION 2: Causal Graph Construction (The Evidence Chain)
# =============================================================================

def build_semiconductor_graph() -> nx.DiGraph:
    """
    Constructs the Directed Acyclic Graph (DAG) representing the 
    diagnosis logic for the specific failure case.
    """
    # Define Triples (Source, Relation, Target)
    # Designed to include V-structures (Colliders) for the algorithm to find.
    triples = [
        # ATE Symptoms
        ('ATE_Scan_Fail', 'INDICATES', 'Logic_Fault'),
        ('ATE_Timing_Slack_-45ps', 'INDICATES', 'Timing_Violation'),
        ('ATE_Voltage_Drop_0.02V', 'CORRELATES', 'High_Impedance'),
        
        # DFT Diagnosis (Collider 1: Logic Fault & Timing Violation -> Suspect Cell)
        ('Logic_Fault', 'LOCALIZED_TO', 'Cell_MUX_SEL_45'),
        ('Timing_Violation', 'LOCALIZED_TO', 'Cell_MUX_SEL_45'),
        
        # Physical Defect (Collider 2: High Impedance & Suspect Cell -> Via3 Defect)
        ('High_Impedance', 'CAUSED_BY', 'Defect_Via3_High_Res'),
        ('Cell_MUX_SEL_45', 'CONTAINS', 'Defect_Via3_High_Res'),
        
        # Root Cause Analysis
        ('Defect_Via3_High_Res', 'ORIGINATES_FROM', 'Process_CMP_Step_12'),
        
        # Process Factors (Collider 3: Multiple Param Drifts -> CMP Step Issue)
        ('Param_Downforce_High', 'AFFECTS', 'Process_CMP_Step_12'),
        ('Param_Pad_Wear_High', 'AFFECTS', 'Process_CMP_Step_12'),
        ('Param_Slurry_Flow_High', 'AFFECTS', 'Process_CMP_Step_12'),
        
        # Fix Action (The Goal)
        ('Process_CMP_Step_12', 'RESOLVED_BY', 'Action_Adjust_CMP_Recipe')
    ]
    
    G = nx.DiGraph()
    for s, r, o in triples:
        G.add_edge(s, o, label=r)
    
    return G

# =============================================================================
# SECTION 3: V-Structure Scoring & Path Finding
# =============================================================================

def has_v_structure(graph: nx.DiGraph, node: str) -> bool:
    """
    Detects if a node is a 'Collider' (V-structure center).
    Structure: Parent_A -> Node <- Parent_B (where A and B are unconnected)
    Interpretation: This node is a critical convergence point of independent factors.
    """
    preds = list(graph.predecessors(node))
    if len(preds) < 2:
        return False
    
    for i in range(len(preds)):
        for j in range(i + 1, len(preds)):
            # Check if parents are independent (no edge between them)
            if not graph.has_edge(preds[i], preds[j]) and not graph.has_edge(preds[j], preds[i]):
                return True
    return False

def get_all_paths(graph: nx.DiGraph, start_nodes: List[str], end_node: str) -> List[List[str]]:
    """
    Finds all simple paths from any start node (ATE Symptom) to the end node (Fix).
    """
    all_paths = []
    for start in start_nodes:
        if start in graph:
            paths = list(nx.all_simple_paths(graph, start, end_node))
            all_paths.extend(paths)
    return all_paths

def rank_paths_by_v_structure(graph: nx.DiGraph, paths: List[List[str]]) -> List[Tuple[List[str], int]]:
    """
    Ranks paths based on the number of V-structures (Colliders) they traverse.
    Higher score = More systematic/structural significance.
    """
    scored_paths = []
    for path in paths:
        score = 0
        # Check intermediate nodes (excluding start/end)
        for node in path[1:-1]:
            if has_v_structure(graph, node):
                score += 1
        scored_paths.append((path, score))
    
    # Sort by score descending
    return sorted(scored_paths, key=lambda x: x[1], reverse=True)

# =============================================================================
# SECTION 4: Pyvis Visualization Engine
# =============================================================================

def visualize_causal_chain(graph: nx.DiGraph, top_path: List[str], filename: str = "qualcomm_rca_graph.html"):
    """
    Generates an interactive HTML graph.
    Highlights the 'Golden Path' (Top Ranked Path) in specific colors.
    """
    net = Network(height="750px", width="100%", bgcolor="#222222", font_color="white", directed=True)
    
    # Define Node Styles
    node_colors = {
        "ATE": "#ff6b6b",       # Red for Symptoms
        "Cell": "#feca57",      # Orange for Location
        "Defect": "#ff9ff3",    # Pink for Physical Defect
        "Process": "#54a0ff",   # Blue for Process
        "Param": "#00d2d3",     # Cyan for Parameters
        "Action": "#1dd1a1"     # Green for Fix
    }

    # Add Nodes
    for node in graph.nodes:
        # Determine color based on node name prefix/content
        color = "#888888" # Default grey
        if "ATE" in node: color = node_colors["ATE"]
        elif "Cell" in node: color = node_colors["Cell"]
        elif "Defect" in node: color = node_colors["Defect"]
        elif "Process" in node: color = node_colors["Process"]
        elif "Param" in node: color = node_colors["Param"]
        elif "Action" in node: color = node_colors["Action"]
        
        # Highlight top path nodes
        size = 20
        if node in top_path:
            size = 35  # Make critical path nodes larger
            # Keep original color but maybe add a border? (Pyvis handles this via size)
            
        net.add_node(node, label=node, color=color, size=size, title=node)

    # Add Edges
    path_edges = list(zip(top_path, top_path[1:]))
    
    for u, v, data in graph.edges(data=True):
        width = 1
        color = "#555555" # Dim grey for non-critical edges
        
        # Highlight top path edges
        if (u, v) in path_edges:
            width = 4
            color = "#f368e0" # Bright Pink/Magenta for the Critical Path
            
        net.add_edge(u, v, title=data['label'], width=width, color=color)

    # Physics Layout options
    net.set_options("""
    var options = {
      "physics": {
        "hierarchicalRepulsion": {
          "centralGravity": 0.0,
          "springLength": 150,
          "springConstant": 0.01,
          "nodeDistance": 200
        },
        "minVelocity": 0.75,
        "solver": "hierarchicalRepulsion"
      },
      "layout": {
        "hierarchical": {
          "enabled": true,
          "direction": "LR",
          "sortMethod": "directed"
        }
      }
    }
    """)
    
    # Save
    net.save_graph(filename)
    print(f"[Visualization] Interactive graph saved to: {os.path.abspath(filename)}")

# =============================================================================
# SECTION 5: Main Execution
# =============================================================================

def main():
    print("-" * 80)
    print("QUALCOMM POST-SILICON RCA: CAUSAL VISUALIZATION & RANKING LAYER")
    print("-" * 80)
    
    # 1. Load Data
    sbert_output = load_sbert_output()
    print(f"[Input] Visualizing RCA for Event: {sbert_output['event_id']}")
    
    # 2. Build Graph
    G = build_semiconductor_graph()
    print(f"[Graph] Built Evidence Chain with {len(G.nodes)} nodes and {len(G.edges)} edges.")
    
    # 3. Define Analysis Scope
    start_nodes = ['ATE_Scan_Fail', 'ATE_Timing_Slack_-45ps', 'ATE_Voltage_Drop_0.02V']
    end_node = 'Action_Adjust_CMP_Recipe'
    
    # 4. Find & Rank Paths (The Core Algorithm)
    all_paths = get_all_paths(G, start_nodes, end_node)
    ranked_paths = rank_paths_by_v_structure(G, all_paths)
    
    if not ranked_paths:
        print("[Error] No paths found from Symptoms to Fix Action!")
        return

    top_path, top_score = ranked_paths[0]
    
    # 5. Generate Text Report
    print("\n[Causal Path Ranking Report]")
    print(f"Total Paths Found: {len(ranked_paths)}")
    print("-" * 60)
    print(f"🏆 TOP RANKED PATH (V-Structure Score: {top_score})")
    print(f"   Why? This path traverses {top_score} system bottlenecks (Colliders).")
    print("-" * 60)
    
    # Formatted path printing
    print("START: ATE Symptom")
    for i, node in enumerate(top_path):
        if i == 0: print(f"  └── {node}")
        else: print(f"      ↓\n  └── {node}")
    print("END:   Recommended Fix")
    
    # 6. Generate Visualization
    visualize_causal_chain(G, top_path)
    
    print("\n" + "=" * 80)
    print("DEMO COMPLETE: Please open 'qualcomm_rca_graph.html' to view the interactive map.")
    print("=" * 80)

if __name__ == "__main__":
    main()
