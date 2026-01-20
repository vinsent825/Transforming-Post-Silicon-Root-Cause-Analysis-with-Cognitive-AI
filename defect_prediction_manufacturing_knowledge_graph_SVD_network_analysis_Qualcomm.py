# -*- coding: utf-8 -*-
"""
Created on Sat Jan 17 00:04:38 2026

@author: vinsent825
"""


import numpy as np
import networkx as nx
from collections import defaultdict
from typing import List, Tuple, Dict, Optional, Any
from dataclasses import dataclass, field
from enum import Enum
import json
from datetime import datetime


# =============================================================================
# SECTION 1: Data Classes and Enums
# =============================================================================

class NodeType(Enum):
    """Node type classification for KG entities"""
    FAILURE_EVENT = "FailureEvent"
    DEFECT_TYPE = "DefectType"
    CELL = "Cell"
    NET = "Net"
    VIA = "Via"
    PROCESS_NODE = "ProcessNode"
    PROCESS_STEP = "ProcessStep"
    EQUIPMENT = "Equipment"
    TEST_PATTERN = "TestPattern"
    DESIGN_RULE = "DesignRule"
    PROCESS_PARAMETER = "ProcessParameter"
    HISTORICAL_CASE = "HistoricalCase"


class EdgeType(Enum):
    """Edge type classification with semantic meaning"""
    DETECTED_IN = "detected_in"           # FailureEvent -> Cell
    HAS_DEFECT = "has_defect"             # Cell -> DefectType
    CAUSED_BY = "caused_by"               # DefectType -> DefectType/Via/ProcessStep
    LOCATED_AT = "located_at"             # Via/Cell -> spatial location
    CONNECTS_TO = "connects_to"           # Cell -> Cell (net connectivity)
    PROCESSED_BY = "processed_by"         # ProcessStep -> Equipment
    CORRELATES_WITH = "correlates_with"   # FailureEvent -> HistoricalCase
    VIOLATES = "violates"                 # Cell/Via -> DesignRule
    INFLUENCES = "influences"             # ProcessStep/Equipment -> Via/Cell
    TRIGGERS = "triggers"                 # TestPattern -> Cell
    HAS_PARAMETER = "has_parameter"       # ProcessStep -> ProcessParameter
    SUSPECTED_CAUSE = "suspected_cause"   # Diagnosis hypothesis


@dataclass
class KGNode:
    """Knowledge Graph Node with typed attributes"""
    node_id: str
    node_type: NodeType
    properties: Dict[str, Any] = field(default_factory=dict)
    
    def __hash__(self):
        return hash(self.node_id)
    
    def __eq__(self, other):
        return self.node_id == other.node_id


@dataclass
class KGEdge:
    """Knowledge Graph Edge with weight and metadata"""
    source_id: str
    target_id: str
    edge_type: EdgeType
    weight: float = 1.0
    confidence: float = 1.0
    properties: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RootCauseCandidate:
    """Root cause candidate with scoring breakdown"""
    defect_type: str
    kg_score: float
    direct_evidence_score: float
    path_influence_score: float
    historical_similarity_score: float
    confidence: float
    metapath: List[str]
    supporting_evidence: Dict[str, Any]
    rule_violations: List[Dict[str, Any]]
    recommended_fix: Optional[Dict[str, Any]] = None


# =============================================================================
# SECTION 2: Edge Weight Configuration
# =============================================================================

class EdgeWeightConfig:
    """
    Edge weight configuration for different relationship types.
    Weights calibrated based on semiconductor domain knowledge.
    """
    
    # Base weights by edge type
    EDGE_TYPE_WEIGHTS = {
        EdgeType.DETECTED_IN: 0.90,        # High confidence from diagnosis tool
        EdgeType.HAS_DEFECT: 0.85,         # Fault model assignment
        EdgeType.CAUSED_BY: 1.00,          # Direct causal link (highest)
        EdgeType.LOCATED_AT: 0.70,         # Spatial relationship
        EdgeType.CONNECTS_TO: 0.60,        # Circuit connectivity
        EdgeType.PROCESSED_BY: 0.65,       # Equipment association
        EdgeType.CORRELATES_WITH: 0.80,    # Historical correlation
        EdgeType.VIOLATES: 0.95,           # Design rule violation (high impact)
        EdgeType.INFLUENCES: 0.75,         # Process influence
        EdgeType.TRIGGERS: 0.55,           # Test pattern trigger
        EdgeType.HAS_PARAMETER: 0.50,      # Parameter linkage
        EdgeType.SUSPECTED_CAUSE: 0.70,    # Hypothesis (medium)
    }
    
    # Multipliers based on confidence level
    CONFIDENCE_MULTIPLIERS = {
        "confirmed": 1.3,     # Confirmed by FA or historical
        "high": 1.1,          # High confidence from diagnosis
        "medium": 1.0,        # Standard confidence
        "low": 0.8,           # Low confidence hypothesis
        "potential": 0.6,     # Potential correlation only
    }
    
    # Defect type severity weights
    DEFECT_SEVERITY_WEIGHTS = {
        "Via_high_resistance": 1.0,
        "Metal_bridging": 0.95,
        "FinFET_variation": 0.85,
        "Contact_resistance": 0.80,
        "Gate_oxide_defect": 0.90,
        "Stuck_at_1": 0.88,
        "Stuck_at_0": 0.88,
        "Transition_delay": 0.82,
        "CMP_non_uniformity": 0.95,
        "Litho_OPC_error": 0.78,
    }
    
    @classmethod
    def get_edge_weight(cls, edge_type: EdgeType, confidence: str = "medium",
                        defect_type: Optional[str] = None) -> float:
        """Calculate final edge weight with multipliers"""
        base_weight = cls.EDGE_TYPE_WEIGHTS.get(edge_type, 0.5)
        conf_mult = cls.CONFIDENCE_MULTIPLIERS.get(confidence, 1.0)
        
        if defect_type:
            defect_mult = cls.DEFECT_SEVERITY_WEIGHTS.get(defect_type, 0.7)
            return base_weight * conf_mult * defect_mult
        
        return base_weight * conf_mult


# =============================================================================
# SECTION 3: Data Parsers
# =============================================================================

class ATEDataParser:
    """Parser for ATE Test Failure Reports (01_ATE_Test_Failure_Reports.md)"""
    
    @staticmethod
    def parse_current_failure(data: Dict) -> Tuple[List[KGNode], List[KGEdge]]:
        """Parse current failure event into KG nodes and edges"""
        nodes = []
        edges = []
        
        # Extract event metadata
        event_id = data["event_metadata"]["event_id"]
        chip_info = data["chip_information"]
        failure_summary = data["failure_summary"]
        
        # Create FailureEvent node
        failure_node = KGNode(
            node_id=event_id,
            node_type=NodeType.FAILURE_EVENT,
            properties={
                "timestamp": data["event_metadata"]["timestamp"],
                "chip_id": chip_info["chip_id"],
                "product": chip_info["product"],
                "process_node": chip_info["process_node"],
                "bin_code": failure_summary["bin_code"],
                "fail_rate_percent": failure_summary["fail_rate_percent"],
                "voltage_measured_v": data["electrical_measurements"]["vdd_measured_v"],
                "frequency_mhz": data["test_conditions"]["frequency_mhz"],
                "temperature_celsius": data["test_conditions"]["temperature_celsius"],
            }
        )
        nodes.append(failure_node)
        
        # Create DefectType nodes from detailed failures
        for failure in data["detailed_failures"]:
            defect_id = f"DEFECT_{failure['pattern_type'].upper()}_{failure['failure_category'].upper()}"
            defect_node = KGNode(
                node_id=defect_id,
                node_type=NodeType.DEFECT_TYPE,
                properties={
                    "pattern_type": failure["pattern_type"],
                    "category": failure["failure_category"],
                    "fail_count": failure["fail_count"],
                    "error_signature": failure["error_signature"],
                }
            )
            nodes.append(defect_node)
            
            # Create edge from failure event to defect type
            edge = KGEdge(
                source_id=event_id,
                target_id=defect_id,
                edge_type=EdgeType.HAS_DEFECT,
                weight=EdgeWeightConfig.get_edge_weight(EdgeType.HAS_DEFECT),
                confidence=failure["fail_count"] / failure_summary["failing_patterns"],
                properties={"pattern_id": failure["pattern_id"]}
            )
            edges.append(edge)
        
        # Create timing violation nodes
        if "timing_analysis" in data:
            for violation in data["timing_analysis"]["timing_violations"]:
                rule_id = f"RULE_{violation['violation_type'].upper()}_SLACK"
                rule_node = KGNode(
                    node_id=rule_id,
                    node_type=NodeType.DESIGN_RULE,
                    properties={
                        "path_id": violation["path_id"],
                        "slack_ps": violation["slack_ps"],
                        "required_time_ps": violation["required_time_ps"],
                        "actual_time_ps": violation["actual_time_ps"],
                        "clock_domain": violation["clock_domain"],
                    }
                )
                nodes.append(rule_node)
                
                # Link failure event to violated rule
                edge = KGEdge(
                    source_id=event_id,
                    target_id=rule_id,
                    edge_type=EdgeType.VIOLATES,
                    weight=EdgeWeightConfig.get_edge_weight(EdgeType.VIOLATES),
                    confidence=0.95,
                    properties={"violation_magnitude": abs(violation["slack_ps"])}
                )
                edges.append(edge)
        
        return nodes, edges
    
    @staticmethod
    def parse_historical_cases(cases: List[Dict]) -> Tuple[List[KGNode], List[KGEdge]]:
        """Parse historical failure cases with confirmed root causes"""
        nodes = []
        edges = []
        
        for case in cases:
            event_id = case["event_metadata"]["event_id"]
            rca = case.get("root_cause_analysis", {})
            
            # Create historical case node
            historical_node = KGNode(
                node_id=event_id,
                node_type=NodeType.HISTORICAL_CASE,
                properties={
                    "timestamp": case["event_metadata"]["timestamp"],
                    "product": case["chip_information"]["product"],
                    "process_node": case["chip_information"]["process_node"],
                    "confirmed_root_cause": rca.get("confirmed_root_cause"),
                    "defect_type": rca.get("defect_type"),
                    "affected_layer": rca.get("affected_layer"),
                    "resolution_days": rca.get("resolution_timeline", {}).get("total_days"),
                    "fix_action": rca.get("fix_implemented", {}).get("action"),
                    "fix_details": rca.get("fix_implemented", {}).get("specific_changes", []),
                    "yield_improvement": rca.get("fix_implemented", {}).get("validation_result"),
                }
            )
            nodes.append(historical_node)
            
            # Create confirmed root cause defect node
            if rca.get("confirmed_root_cause"):
                root_cause_id = f"ROOT_CAUSE_{rca['confirmed_root_cause'].upper()}"
                rc_node = KGNode(
                    node_id=root_cause_id,
                    node_type=NodeType.DEFECT_TYPE,
                    properties={
                        "defect_name": rca["confirmed_root_cause"],
                        "mechanism": rca.get("failure_mechanism"),
                        "resistance_measured": rca.get("resistance_measured_ohm"),
                        "resistance_spec": rca.get("resistance_spec_max_ohm"),
                        "is_confirmed": True,
                    }
                )
                nodes.append(rc_node)
                
                # Link historical case to confirmed root cause (high weight)
                edge = KGEdge(
                    source_id=event_id,
                    target_id=root_cause_id,
                    edge_type=EdgeType.CAUSED_BY,
                    weight=EdgeWeightConfig.get_edge_weight(EdgeType.CAUSED_BY, "confirmed"),
                    confidence=1.0,  # Confirmed by FA
                    properties={"confirmation_method": "failure_analysis"}
                )
                edges.append(edge)
            
            # Store similarity score if available
            if "similarity_score" in case:
                historical_node.properties["overall_similarity"] = case["similarity_score"]["overall"]
                historical_node.properties["feature_similarity"] = case["similarity_score"]["feature_similarity"]
        
        return nodes, edges


class DFTDataParser:
    """Parser for DFT Scan Chain Diagnosis (02_DFT_Scan_Chain_Diagnosis.md)"""
    
    @staticmethod
    def parse_diagnosis_result(data: Dict) -> Tuple[List[KGNode], List[KGEdge]]:
        """Parse DFT diagnosis result into KG nodes and edges"""
        nodes = []
        edges = []
        
        event_id = data["diagnosis_metadata"]["event_id"]
        
        # Parse suspect cells
        for suspect in data["suspect_cells_detailed"]:
            cell_id = suspect["cell_id"]
            cell_name = suspect["cell_name"]
            
            # Create Cell node
            cell_node = KGNode(
                node_id=cell_id,
                node_type=NodeType.CELL,
                properties={
                    "cell_name": cell_name,
                    "cell_type": suspect["cell_type"],
                    "library": suspect["library_cell"],
                    "location_x_um": suspect["location"]["x_um"],
                    "location_y_um": suspect["location"]["y_um"],
                    "layer": suspect["location"]["layer"],
                    "diagnosis_confidence": suspect["confidence_metrics"]["diagnosis_confidence"],
                    "fault_model": suspect["fault_model"]["primary_fault"],
                    "fault_site": suspect["fault_model"]["fault_site"],
                }
            )
            nodes.append(cell_node)
            
            # Create edge: FailureEvent -> detected_in -> Cell
            detect_edge = KGEdge(
                source_id=event_id,
                target_id=cell_id,
                edge_type=EdgeType.DETECTED_IN,
                weight=EdgeWeightConfig.get_edge_weight(EdgeType.DETECTED_IN),
                confidence=suspect["confidence_metrics"]["diagnosis_confidence"],
                properties={
                    "diagnosis_tool": data["diagnosis_metadata"]["diagnosis_tool"],
                    "failing_vectors": suspect["confidence_metrics"]["unique_failing_vectors"],
                }
            )
            edges.append(detect_edge)
            
            # Create DefectType node for fault model
            fault_type = suspect["fault_model"]["primary_fault"]
            fault_id = f"FAULT_{fault_type.upper().replace('-', '_')}"
            fault_node = KGNode(
                node_id=fault_id,
                node_type=NodeType.DEFECT_TYPE,
                properties={
                    "fault_model": fault_type,
                    "category": "Logic_Fault" if "stuck" in fault_type.lower() else "Timing_Fault",
                }
            )
            nodes.append(fault_node)
            
            # Create edge: Cell -> has_defect -> DefectType
            defect_edge = KGEdge(
                source_id=cell_id,
                target_id=fault_id,
                edge_type=EdgeType.HAS_DEFECT,
                weight=EdgeWeightConfig.get_edge_weight(EdgeType.HAS_DEFECT),
                confidence=suspect["confidence_metrics"]["diagnosis_confidence"],
            )
            edges.append(defect_edge)
            
            # Parse critical via information
            if "physical_analysis" in suspect and "critical_via" in suspect["physical_analysis"]:
                via_info = suspect["physical_analysis"]["critical_via"]
                via_id = via_info["via_id"]
                
                via_node = KGNode(
                    node_id=via_id,
                    node_type=NodeType.VIA,
                    properties={
                        "via_type": via_info["via_type"],
                        "via_size_nm": via_info["via_size_nm"],
                        "resistance_spec_ohm": via_info["via_resistance_spec_ohm"],
                        "resistance_estimated_ohm": via_info["via_resistance_estimated_ohm"],
                        "is_suspect": True,
                    }
                )
                nodes.append(via_node)
                
                # Create edge: Via -> located_at -> Cell
                loc_edge = KGEdge(
                    source_id=via_id,
                    target_id=cell_id,
                    edge_type=EdgeType.LOCATED_AT,
                    weight=EdgeWeightConfig.get_edge_weight(EdgeType.LOCATED_AT),
                    confidence=0.9,
                    properties={"spatial_relationship": "within_cell"}
                )
                edges.append(loc_edge)
                
                # Check for resistance violation
                if via_info["via_resistance_estimated_ohm"] > via_info["via_resistance_spec_ohm"]:
                    # Create Via_high_resistance defect node
                    via_defect_id = "ROOT_CAUSE_VIA_HIGH_RESISTANCE"
                    via_defect_node = KGNode(
                        node_id=via_defect_id,
                        node_type=NodeType.DEFECT_TYPE,
                        properties={
                            "defect_name": "Via_high_resistance",
                            "category": "Physical_Defect",
                            "severity": "High",
                        }
                    )
                    nodes.append(via_defect_node)
                    
                    # Create edge: Fault -> caused_by -> Via_high_resistance
                    cause_edge = KGEdge(
                        source_id=fault_id,
                        target_id=via_defect_id,
                        edge_type=EdgeType.CAUSED_BY,
                        weight=EdgeWeightConfig.get_edge_weight(EdgeType.CAUSED_BY, "high"),
                        confidence=0.78,  # From Bayesian inference
                        properties={
                            "resistance_measured": via_info["via_resistance_estimated_ohm"],
                            "resistance_spec": via_info["via_resistance_spec_ohm"],
                        }
                    )
                    edges.append(cause_edge)
                    
                    # Create edge: Via_high_resistance -> caused_by -> Via
                    via_cause_edge = KGEdge(
                        source_id=via_defect_id,
                        target_id=via_id,
                        edge_type=EdgeType.CAUSED_BY,
                        weight=EdgeWeightConfig.get_edge_weight(EdgeType.CAUSED_BY, "high"),
                        confidence=0.85,
                    )
                    edges.append(via_cause_edge)
        
        # Parse connectivity information
        if "spatial_correlation_analysis" in data:
            corr = data["spatial_correlation_analysis"]
            if "potential_common_defect" in corr.get("suspect_cell_proximity", {}):
                # Add systematic issue hypothesis
                systematic_id = "HYPOTHESIS_SYSTEMATIC_VIA3"
                systematic_node = KGNode(
                    node_id=systematic_id,
                    node_type=NodeType.DEFECT_TYPE,
                    properties={
                        "defect_name": corr["suspect_cell_proximity"]["potential_common_defect"],
                        "category": "Systematic_Defect",
                        "shared_layers": corr["suspect_cell_proximity"]["shared_metal_layers"],
                    }
                )
                nodes.append(systematic_node)
        
        return nodes, edges


class FabDataParser:
    """Parser for Fab Process Yield Data (03_Fab_Process_Yield_Data.md)"""
    
    @staticmethod
    def parse_process_data(data: Dict) -> Tuple[List[KGNode], List[KGEdge]]:
        """Parse fab process data into KG nodes and edges"""
        nodes = []
        edges = []
        
        lot_info = data["lot_information"]
        lot_id = lot_info["lot_id"]
        
        # Create ProcessNode for technology
        process_node_id = f"PROCESS_{lot_info['process_node']}"
        process_node = KGNode(
            node_id=process_node_id,
            node_type=NodeType.PROCESS_NODE,
            properties={
                "node_name": lot_info["process_node"],
                "foundry": lot_info["foundry"],
                "technology": lot_info["technology"],
            }
        )
        nodes.append(process_node)
        
        # Parse critical process steps
        for step in data["critical_process_steps"]:
            step_id = step["step_id"]
            
            # Create ProcessStep node
            step_node = KGNode(
                node_id=step_id,
                node_type=NodeType.PROCESS_STEP,
                properties={
                    "step_name": step["step_name"],
                    "equipment": step["equipment"],
                    "timestamp": step["timestamp"],
                    "parameters": step["parameters"],
                    "quality_result": step["quality_metrics"]["result"],
                }
            )
            nodes.append(step_node)
            
            # Create Equipment node
            equip_id = step["equipment"]
            equip_node = KGNode(
                node_id=equip_id,
                node_type=NodeType.EQUIPMENT,
                properties={
                    "equipment_type": step["step_name"].split("_")[0],
                }
            )
            nodes.append(equip_node)
            
            # Create edge: ProcessStep -> processed_by -> Equipment
            proc_edge = KGEdge(
                source_id=step_id,
                target_id=equip_id,
                edge_type=EdgeType.PROCESSED_BY,
                weight=EdgeWeightConfig.get_edge_weight(EdgeType.PROCESSED_BY),
                confidence=1.0,
            )
            edges.append(proc_edge)
            
            # Check for anomaly and create causal links
            if "anomaly_detected" in step:
                anomaly = step["anomaly_detected"]
                
                # Create ProcessParameter node for anomaly
                param_id = f"PARAM_{step_id}_ANOMALY"
                param_node = KGNode(
                    node_id=param_id,
                    node_type=NodeType.PROCESS_PARAMETER,
                    properties={
                        "issue": anomaly["issue"],
                        "severity": anomaly["severity"],
                        "affected_region": anomaly["affected_region"],
                        "root_cause_hypothesis": anomaly["root_cause_hypothesis"],
                    }
                )
                nodes.append(param_node)
                
                # Create edge: ProcessStep -> has_parameter -> ProcessParameter
                param_edge = KGEdge(
                    source_id=step_id,
                    target_id=param_id,
                    edge_type=EdgeType.HAS_PARAMETER,
                    weight=EdgeWeightConfig.get_edge_weight(EdgeType.HAS_PARAMETER),
                    confidence=0.85,
                )
                edges.append(param_edge)
                
                # Link to CMP_non_uniformity defect if CMP step
                if "CMP" in step["step_name"]:
                    cmp_defect_id = "ROOT_CAUSE_CMP_NON_UNIFORMITY"
                    cmp_defect_node = KGNode(
                        node_id=cmp_defect_id,
                        node_type=NodeType.DEFECT_TYPE,
                        properties={
                            "defect_name": "CMP_non_uniformity",
                            "category": "Process_Defect",
                            "severity": anomaly["severity"],
                        }
                    )
                    nodes.append(cmp_defect_node)
                    
                    # Create edge: ProcessParameter -> caused_by -> CMP_defect
                    cmp_edge = KGEdge(
                        source_id=param_id,
                        target_id=cmp_defect_id,
                        edge_type=EdgeType.CAUSED_BY,
                        weight=EdgeWeightConfig.get_edge_weight(EdgeType.CAUSED_BY, "high"),
                        confidence=0.75,
                    )
                    edges.append(cmp_edge)
                    
                    # Link CMP defect to Via high resistance
                    via_defect_id = "ROOT_CAUSE_VIA_HIGH_RESISTANCE"
                    cmp_via_edge = KGEdge(
                        source_id=cmp_defect_id,
                        target_id=via_defect_id,
                        edge_type=EdgeType.CAUSED_BY,
                        weight=EdgeWeightConfig.get_edge_weight(EdgeType.CAUSED_BY, "high"),
                        confidence=0.82,
                        properties={"mechanism": "via_top_surface_recess"}
                    )
                    edges.append(cmp_via_edge)
        
        # Parse WAT (Wafer Acceptance Test) results
        if "wafer_acceptance_test" in data:
            wat = data["wafer_acceptance_test"]
            elec_params = wat["electrical_parameters"]
            
            # Check Via3 resistance spec violation
            if elec_params["via3_resistance_mean_ohm"] > elec_params["via3_resistance_spec_max_ohm"]:
                # Create design rule violation
                rule_id = "RULE_VIA3_RESISTANCE"
                rule_node = KGNode(
                    node_id=rule_id,
                    node_type=NodeType.DESIGN_RULE,
                    properties={
                        "rule_name": "Via3_max_resistance",
                        "rule_type": "resistance",
                        "spec_value": elec_params["via3_resistance_spec_max_ohm"],
                        "measured_value": elec_params["via3_resistance_mean_ohm"],
                        "cpk": elec_params["via3_resistance_cpk"],
                        "violated": True,
                    }
                )
                nodes.append(rule_node)
                
                # Link Via_high_resistance to rule violation
                via_defect_id = "ROOT_CAUSE_VIA_HIGH_RESISTANCE"
                rule_edge = KGEdge(
                    source_id=via_defect_id,
                    target_id=rule_id,
                    edge_type=EdgeType.VIOLATES,
                    weight=EdgeWeightConfig.get_edge_weight(EdgeType.VIOLATES),
                    confidence=0.95,
                    properties={
                        "violation_magnitude": elec_params["via3_resistance_mean_ohm"] - elec_params["via3_resistance_spec_max_ohm"]
                    }
                )
                edges.append(rule_edge)
        
        return nodes, edges


# =============================================================================
# SECTION 4: Knowledge Graph Engine
# =============================================================================

class SemiconductorKnowledgeGraph:
    """
    Main Knowledge Graph engine for semiconductor root cause analysis.
    
    Implements:
    - Multi-source data integration (ATE, DFT, Fab)
    - Weighted directed graph with typed edges
    - Multi-hop path analysis with geometric decay
    - SVD-based latent factor extraction
    - Historical case similarity matching
    """
    
    def __init__(self):
        """Initialize the Knowledge Graph"""
        self.graph = nx.DiGraph()
        self.nodes: Dict[str, KGNode] = {}
        self.edges: List[KGEdge] = []
        
        # Adjacency matrix for SVD analysis
        self.adjacency_matrix: Optional[np.ndarray] = None
        self.entity_to_idx: Dict[str, int] = {}
        self.idx_to_entity: Dict[int, str] = {}
        
        # Defect-specific matrices
        self.defect_evidence_matrix: Optional[np.ndarray] = None
        self.defect_ids: List[str] = []
        self.evidence_ids: List[str] = []
        
        # Path analysis configuration
        self.path_cutoff = 5           # Maximum path length
        self.decay_factor = 0.9        # Geometric decay per hop
        self.sigmoid_factor = 3        # Sigmoid compression factor
        
    def add_node(self, node: KGNode) -> None:
        """Add a node to the KG"""
        if node.node_id not in self.nodes:
            self.nodes[node.node_id] = node
            self.graph.add_node(node.node_id, **{
                "type": node.node_type.value,
                **node.properties
            })
    
    def add_edge(self, edge: KGEdge) -> None:
        """Add an edge to the KG"""
        # Ensure nodes exist
        if edge.source_id not in self.nodes or edge.target_id not in self.nodes:
            return
        
        self.edges.append(edge)
        self.graph.add_edge(
            edge.source_id, 
            edge.target_id,
            edge_type=edge.edge_type.value,
            weight=edge.weight,
            confidence=edge.confidence,
            **edge.properties
        )
    
    def load_ate_data(self, current_failure: Dict, historical_cases: List[Dict]) -> None:
        """Load ATE test failure data into KG"""
        # Parse current failure
        nodes, edges = ATEDataParser.parse_current_failure(current_failure)
        for node in nodes:
            self.add_node(node)
        for edge in edges:
            self.add_edge(edge)
        
        # Parse historical cases
        hist_nodes, hist_edges = ATEDataParser.parse_historical_cases(historical_cases)
        for node in hist_nodes:
            self.add_node(node)
        for edge in hist_edges:
            self.add_edge(edge)
        
        # Create correlation edges between current and historical
        current_event_id = current_failure["event_metadata"]["event_id"]
        for case in historical_cases:
            hist_id = case["event_metadata"]["event_id"]
            if "similarity_score" in case:
                sim_score = case["similarity_score"]["overall"]
                
                corr_edge = KGEdge(
                    source_id=current_event_id,
                    target_id=hist_id,
                    edge_type=EdgeType.CORRELATES_WITH,
                    weight=EdgeWeightConfig.get_edge_weight(EdgeType.CORRELATES_WITH) * sim_score,
                    confidence=sim_score,
                    properties={
                        "similarity_score": sim_score,
                        "feature_similarity": case["similarity_score"]["feature_similarity"],
                    }
                )
                self.add_edge(corr_edge)
    
    def load_dft_data(self, diagnosis_data: Dict) -> None:
        """Load DFT scan chain diagnosis data into KG"""
        nodes, edges = DFTDataParser.parse_diagnosis_result(diagnosis_data)
        for node in nodes:
            self.add_node(node)
        for edge in edges:
            self.add_edge(edge)
    
    def load_fab_data(self, process_data: Dict) -> None:
        """Load Fab process data into KG"""
        nodes, edges = FabDataParser.parse_process_data(process_data)
        for node in nodes:
            self.add_node(node)
        for edge in edges:
            self.add_edge(edge)
    
    def build_matrices(self) -> None:
        """Build adjacency and defect-evidence matrices for analysis"""
        # Build entity index mapping
        entities = list(self.nodes.keys())
        self.entity_to_idx = {e: i for i, e in enumerate(entities)}
        self.idx_to_entity = {i: e for i, e in enumerate(entities)}
        
        n = len(entities)
        self.adjacency_matrix = np.zeros((n, n))
        
        # Fill adjacency matrix with weighted edges
        for edge in self.edges:
            if edge.source_id in self.entity_to_idx and edge.target_id in self.entity_to_idx:
                i = self.entity_to_idx[edge.source_id]
                j = self.entity_to_idx[edge.target_id]
                
                # Apply edge type multiplier
                weight = edge.weight * edge.confidence
                if edge.edge_type == EdgeType.CAUSED_BY:
                    weight *= 1.3
                elif edge.edge_type == EdgeType.SUSPECTED_CAUSE:
                    weight *= 0.9
                
                self.adjacency_matrix[i, j] = weight
        
        # Build defect-evidence matrix
        self.defect_ids = [
            nid for nid, node in self.nodes.items() 
            if node.node_type == NodeType.DEFECT_TYPE and "ROOT_CAUSE" in nid
        ]
        
        self.evidence_ids = [
            nid for nid, node in self.nodes.items()
            if node.node_type in [NodeType.CELL, NodeType.VIA, NodeType.DESIGN_RULE]
        ]
        
        if self.defect_ids and self.evidence_ids:
            self.defect_evidence_matrix = np.zeros((len(self.defect_ids), len(self.evidence_ids)))
            
            defect_idx_map = {d: i for i, d in enumerate(self.defect_ids)}
            evidence_idx_map = {e: i for i, e in enumerate(self.evidence_ids)}
            
            # Direct edges
            for edge in self.edges:
                if edge.source_id in defect_idx_map and edge.target_id in evidence_idx_map:
                    di = defect_idx_map[edge.source_id]
                    ei = evidence_idx_map[edge.target_id]
                    self.defect_evidence_matrix[di, ei] = edge.weight * edge.confidence
                elif edge.target_id in defect_idx_map and edge.source_id in evidence_idx_map:
                    di = defect_idx_map[edge.target_id]
                    ei = evidence_idx_map[edge.source_id]
                    self.defect_evidence_matrix[di, ei] = edge.weight * edge.confidence
            
            # Multi-hop path contribution
            for defect in self.defect_ids:
                for evidence in self.evidence_ids:
                    if self.defect_evidence_matrix[defect_idx_map[defect], evidence_idx_map[evidence]] == 0:
                        path_score = self._compute_path_score(defect, evidence)
                        if path_score > 0:
                            self.defect_evidence_matrix[defect_idx_map[defect], evidence_idx_map[evidence]] = path_score
    
    def _compute_path_score(self, source: str, target: str) -> float:
        """
        Compute path-based influence score between source and target.
        Uses geometric decay and averages all paths.
        """
        try:
            paths = list(nx.all_simple_paths(self.graph, source, target, cutoff=self.path_cutoff))
            if not paths:
                # Try reverse direction
                paths = list(nx.all_simple_paths(self.graph, target, source, cutoff=self.path_cutoff))
            
            if not paths:
                return 0.0
            
            path_weights = []
            for path in paths:
                weight = 1.0
                for i in range(len(path) - 1):
                    edge_data = self.graph.get_edge_data(path[i], path[i+1])
                    if edge_data:
                        w = edge_data.get("weight", 0.5)
                        # Apply edge type multiplier
                        if edge_data.get("edge_type") == EdgeType.CAUSED_BY.value:
                            w *= 1.3
                        elif edge_data.get("edge_type") == EdgeType.SUSPECTED_CAUSE.value:
                            w *= 0.9
                        weight *= w
                
                # Apply geometric decay
                weight *= self.decay_factor ** (len(path) - 1)
                path_weights.append(weight)
            
            return np.mean(path_weights) if path_weights else 0.0
        
        except nx.NetworkXNoPath:
            return 0.0
    
    def _sigmoid_compress(self, value: float) -> float:
        """Apply sigmoid compression with configurable factor"""
        return 1 / (1 + np.exp(-self.sigmoid_factor * (value - 0.5)))
    
    def compute_svd_factors(self, variance_threshold: float = 0.90) -> np.ndarray:
        """
        Compute SVD latent factors from defect-evidence matrix.
        Returns reconstructed matrix capturing key patterns.
        """
        if self.defect_evidence_matrix is None or self.defect_evidence_matrix.size == 0:
            return np.array([])
        
        try:
            U, S, Vt = np.linalg.svd(self.defect_evidence_matrix, full_matrices=False)
            
            # Determine number of components for variance threshold
            total_variance = np.sum(S ** 2)
            cumulative_variance = np.cumsum(S ** 2) / total_variance
            k = np.argmax(cumulative_variance >= variance_threshold) + 1
            k = max(1, min(k, len(S)))
            
            # Reconstruct with top-k components
            svd_matrix = U[:, :k] @ np.diag(S[:k]) @ Vt[:k, :]
            return svd_matrix
        
        except np.linalg.LinAlgError:
            return self.defect_evidence_matrix.copy()
    
    def find_best_path(self, source: str, target: str) -> Tuple[float, List[str]]:
        """Find the highest-weight path between source and target"""
        try:
            paths = list(nx.all_simple_paths(self.graph, source, target, cutoff=self.path_cutoff))
            if not paths:
                return 0.0, []
            
            best_weight = -1
            best_path = []
            
            for path in paths:
                weight = 1.0
                for i in range(len(path) - 1):
                    edge_data = self.graph.get_edge_data(path[i], path[i+1])
                    if edge_data:
                        w = edge_data.get("weight", 0.5)
                        if edge_data.get("edge_type") == EdgeType.CAUSED_BY.value:
                            w *= 1.3
                        weight *= w
                
                weight *= self.decay_factor ** (len(path) - 1)
                
                if weight > best_weight:
                    best_weight = weight
                    best_path = path
            
            return self._sigmoid_compress(best_weight), best_path
        
        except nx.NetworkXNoPath:
            return 0.0, []
    
    def get_historical_similarity(self, current_event_id: str) -> Dict[str, Dict]:
        """Get similarity scores with historical cases"""
        similarities = {}
        
        for edge in self.edges:
            if (edge.source_id == current_event_id and 
                edge.edge_type == EdgeType.CORRELATES_WITH):
                
                hist_node = self.nodes.get(edge.target_id)
                if hist_node and hist_node.node_type == NodeType.HISTORICAL_CASE:
                    similarities[edge.target_id] = {
                        "similarity_score": edge.confidence,
                        "confirmed_root_cause": hist_node.properties.get("confirmed_root_cause"),
                        "fix_action": hist_node.properties.get("fix_action"),
                        "fix_details": hist_node.properties.get("fix_details", []),
                        "resolution_days": hist_node.properties.get("resolution_days"),
                        "yield_improvement": hist_node.properties.get("yield_improvement"),
                    }
        
        return similarities
    
    def analyze_root_causes(self, event_id: str) -> List[RootCauseCandidate]:
        """
        Main analysis function: identify and rank root cause candidates.
        
        Scoring formula:
        final_score = sigmoid(0.4 * direct_score + 0.3 * svd_score + 0.3 * path_score) * history_boost
        """
        # Build matrices if not already done
        if self.adjacency_matrix is None:
            self.build_matrices()
        
        candidates = []
        
        # Get SVD factors
        svd_matrix = self.compute_svd_factors()
        
        # Get historical similarities
        historical = self.get_historical_similarity(event_id)
        
        # Score each defect type
        defect_idx_map = {d: i for i, d in enumerate(self.defect_ids)}
        evidence_idx_map = {e: i for i, e in enumerate(self.evidence_ids)}
        
        for defect_id in self.defect_ids:
            defect_node = self.nodes.get(defect_id)
            if not defect_node:
                continue
            
            di = defect_idx_map[defect_id]
            
            # 1. Direct evidence score (from matrix)
            if self.defect_evidence_matrix is not None and self.defect_evidence_matrix.shape[1] > 0:
                direct_score = np.mean(self.defect_evidence_matrix[di, :])
            else:
                direct_score = 0.0
            
            # 2. SVD latent factor score
            if svd_matrix.size > 0 and di < svd_matrix.shape[0]:
                svd_score = np.mean(svd_matrix[di, :])
            else:
                svd_score = 0.0
            
            # 3. Path influence score (from event to defect)
            path_score, best_path = self.find_best_path(event_id, defect_id)
            
            # 4. Historical similarity boost
            history_boost = 1.0
            matching_historical = None
            for hist_id, hist_info in historical.items():
                if hist_info.get("confirmed_root_cause", "").lower() in defect_id.lower():
                    history_boost = 1.0 + (hist_info["similarity_score"] * 0.5)
                    matching_historical = hist_info
                    break
            
            # Combine scores
            raw_score = 0.4 * direct_score + 0.3 * svd_score + 0.3 * path_score
            final_score = self._sigmoid_compress(raw_score) * history_boost
            
            # Get rule violations
            rule_violations = []
            for edge in self.edges:
                if edge.source_id == defect_id and edge.edge_type == EdgeType.VIOLATES:
                    rule_node = self.nodes.get(edge.target_id)
                    if rule_node:
                        rule_violations.append({
                            "rule_id": edge.target_id,
                            "rule_name": rule_node.properties.get("rule_name"),
                            "spec_value": rule_node.properties.get("spec_value"),
                            "measured_value": rule_node.properties.get("measured_value"),
                            "violation_magnitude": edge.properties.get("violation_magnitude"),
                        })
            
            # Build supporting evidence
            supporting_evidence = {
                "direct_edges": [],
                "historical_cases": [],
            }
            
            for edge in self.edges:
                if edge.target_id == defect_id:
                    supporting_evidence["direct_edges"].append({
                        "source": edge.source_id,
                        "edge_type": edge.edge_type.value,
                        "confidence": edge.confidence,
                    })
            
            if matching_historical:
                supporting_evidence["historical_cases"].append(matching_historical)
            
            # Build recommended fix from historical data
            recommended_fix = None
            if matching_historical:
                recommended_fix = {
                    "action": matching_historical.get("fix_action"),
                    "details": matching_historical.get("fix_details", []),
                    "expected_resolution_days": matching_historical.get("resolution_days"),
                    "expected_yield_improvement": matching_historical.get("yield_improvement"),
                }
            
            # Calculate confidence
            confidence = self._calculate_confidence(direct_score, svd_score, path_score, history_boost)
            
            candidate = RootCauseCandidate(
                defect_type=defect_node.properties.get("defect_name", defect_id),
                kg_score=final_score,
                direct_evidence_score=direct_score,
                path_influence_score=path_score,
                historical_similarity_score=history_boost - 1.0,
                confidence=confidence,
                metapath=best_path,
                supporting_evidence=supporting_evidence,
                rule_violations=rule_violations,
                recommended_fix=recommended_fix,
            )
            candidates.append(candidate)
        
        # Sort by score descending
        candidates.sort(key=lambda x: x.kg_score, reverse=True)
        
        return candidates
    
    def _calculate_confidence(self, direct: float, svd: float, path: float, history_boost: float) -> float:
        """Calculate prediction confidence based on score consistency"""
        scores = [direct, svd, path]
        mean_score = np.mean(scores)
        std_score = np.std(scores)
        
        # Consistency factor (lower std = higher consistency)
        consistency = 1 - min(std_score / (mean_score + 1e-10), 1)
        
        # History confirmation factor
        history_factor = 0.5 + min(history_boost - 1.0, 0.5)
        
        confidence = 0.6 * consistency + 0.4 * history_factor
        return float(min(1.0, max(0.0, confidence)))
    
    def get_graph_statistics(self) -> Dict:
        """Get statistics about the knowledge graph"""
        return {
            "total_nodes": len(self.nodes),
            "total_edges": len(self.edges),
            "node_types": {
                nt.value: sum(1 for n in self.nodes.values() if n.node_type == nt)
                for nt in NodeType
            },
            "edge_types": {
                et.value: sum(1 for e in self.edges if e.edge_type == et)
                for et in EdgeType
            },
            "graph_density": nx.density(self.graph) if self.graph.number_of_nodes() > 0 else 0,
            "connected_components": nx.number_weakly_connected_components(self.graph),
        }


# =============================================================================
# SECTION 5: Main Analysis Pipeline
# =============================================================================

class SemiconductorRootCauseAnalyzer:
    """
    High-level analyzer that orchestrates the complete root cause analysis pipeline.
    
    This class provides the interface for the Qualcomm demo:
    - Load data from all three sources
    - Build and analyze knowledge graph
    - Generate structured output for Bayesian layer
    """
    
    def __init__(self):
        """Initialize the analyzer"""
        self.kg = SemiconductorKnowledgeGraph()
        self.analysis_timestamp = None
        self.event_id = None
    
    def load_data(self, ate_current: Dict, ate_historical: List[Dict],
                  dft_data: Dict, fab_data: Dict) -> None:
        """Load all data sources into the knowledge graph"""
        self.event_id = ate_current["event_metadata"]["event_id"]
        self.analysis_timestamp = datetime.now().isoformat()
        
        print(f"[KG Layer] Loading data for event: {self.event_id}")
        
        # Load ATE data
        self.kg.load_ate_data(ate_current, ate_historical)
        print(f"  - Loaded ATE data: {len(ate_historical)} historical cases")
        
        # Load DFT data
        self.kg.load_dft_data(dft_data)
        print(f"  - Loaded DFT diagnosis data")
        
        # Load Fab data
        self.kg.load_fab_data(fab_data)
        print(f"  - Loaded Fab process data")
        
        # Build matrices
        self.kg.build_matrices()
        
        stats = self.kg.get_graph_statistics()
        print(f"  - KG Statistics: {stats['total_nodes']} nodes, {stats['total_edges']} edges")
    
    def analyze(self) -> Dict:
        """
        Run the complete root cause analysis.
        
        Returns structured output for the Bayesian inference layer.
        """
        print(f"\n[KG Layer] Analyzing root causes for: {self.event_id}")
        
        # Get root cause candidates
        candidates = self.kg.analyze_root_causes(self.event_id)
        
        # Build output structure
        output = {
            "event_id": self.event_id,
            "analysis_timestamp": self.analysis_timestamp,
            "kg_statistics": self.kg.get_graph_statistics(),
            "candidate_root_causes": [],
            "process_parameters_involved": [],
            "historical_case_matches": [],
        }
        
        # Process candidates
        for candidate in candidates:
            output["candidate_root_causes"].append({
                "defect_type": candidate.defect_type,
                "kg_score": round(candidate.kg_score, 4),
                "score_breakdown": {
                    "direct_evidence": round(candidate.direct_evidence_score, 4),
                    "path_influence": round(candidate.path_influence_score, 4),
                    "historical_similarity": round(candidate.historical_similarity_score, 4),
                },
                "confidence": round(candidate.confidence, 4),
                "metapath": candidate.metapath,
                "rule_violations": candidate.rule_violations,
                "recommended_fix": candidate.recommended_fix,
            })
            
            # Collect supporting evidence for top candidates
            if candidate.kg_score > 0.5:
                if candidate.supporting_evidence.get("historical_cases"):
                    for hist in candidate.supporting_evidence["historical_cases"]:
                        if hist not in output["historical_case_matches"]:
                            output["historical_case_matches"].append(hist)
        
        # Get involved process parameters
        for node_id, node in self.kg.nodes.items():
            if node.node_type == NodeType.PROCESS_PARAMETER:
                output["process_parameters_involved"].append({
                    "parameter_id": node_id,
                    "issue": node.properties.get("issue"),
                    "severity": node.properties.get("severity"),
                    "hypothesis": node.properties.get("root_cause_hypothesis"),
                })
        
        return output
    
    def print_analysis_report(self, output: Dict) -> None:
        """Print a formatted analysis report"""
        print("\n" + "="*80)
        print("SEMICONDUCTOR ROOT CAUSE ANALYSIS REPORT")
        print("Knowledge Graph Layer Output")
        print("="*80)
        
        print(f"\nEvent ID: {output['event_id']}")
        print(f"Analysis Time: {output['analysis_timestamp']}")
        
        print(f"\nKG Statistics:")
        stats = output['kg_statistics']
        print(f"  - Total Nodes: {stats['total_nodes']}")
        print(f"  - Total Edges: {stats['total_edges']}")
        print(f"  - Graph Density: {stats['graph_density']:.4f}")
        
        print("\n" + "-"*80)
        print("CANDIDATE ROOT CAUSES (Ranked by KG Score)")
        print("-"*80)
        
        for i, candidate in enumerate(output['candidate_root_causes'], 1):
            print(f"\n[Rank {i}] {candidate['defect_type']}")
            print(f"  KG Score: {candidate['kg_score']:.4f}")
            print(f"  Confidence: {candidate['confidence']:.4f}")
            print(f"  Score Breakdown:")
            print(f"    - Direct Evidence: {candidate['score_breakdown']['direct_evidence']:.4f}")
            print(f"    - Path Influence: {candidate['score_breakdown']['path_influence']:.4f}")
            print(f"    - Historical Similarity: {candidate['score_breakdown']['historical_similarity']:.4f}")
            
            if candidate['metapath']:
                print(f"  Metapath: {' -> '.join(candidate['metapath'][:5])}...")
            
            if candidate['rule_violations']:
                print(f"  Rule Violations:")
                for violation in candidate['rule_violations']:
                    print(f"    - {violation['rule_name']}: {violation.get('measured_value')} > {violation.get('spec_value')}")
            
            if candidate['recommended_fix']:
                print(f"  Recommended Fix:")
                print(f"    - Action: {candidate['recommended_fix']['action']}")
                if candidate['recommended_fix']['details']:
                    for detail in candidate['recommended_fix']['details'][:3]:
                        print(f"      * {detail}")
                print(f"    - Expected Resolution: {candidate['recommended_fix']['expected_resolution_days']} days")
        
        print("\n" + "-"*80)
        print("HISTORICAL CASE MATCHES")
        print("-"*80)
        
        for hist in output['historical_case_matches']:
            print(f"\n  Case: {hist.get('confirmed_root_cause')}")
            print(f"  Similarity: {hist.get('similarity_score', 0):.2f}")
            print(f"  Resolution: {hist.get('resolution_days')} days")
            print(f"  Yield Impact: {hist.get('yield_improvement')}")
        
        print("\n" + "-"*80)
        print("PROCESS PARAMETERS INVOLVED")
        print("-"*80)
        
        for param in output['process_parameters_involved']:
            print(f"\n  Parameter: {param['parameter_id']}")
            print(f"  Issue: {param['issue']}")
            print(f"  Severity: {param['severity']}")
            print(f"  Hypothesis: {param['hypothesis']}")
        
        print("\n" + "="*80)
        print("END OF REPORT")
        print("="*80)


# =============================================================================
# SECTION 6: Demo Data and Main Execution
# =============================================================================

def create_demo_data() -> Tuple[Dict, List[Dict], Dict, Dict]:
    """
    Create demo data structures matching the uploaded documents.
    In production, these would be parsed from the actual files.
    """
    
    # Current ATE failure (from 01_ATE_Test_Failure_Reports.md)
    ate_current = {
        "event_metadata": {
            "event_id": "FT_20251215_001",
            "timestamp": "2025-12-15T14:23:07Z",
            "test_facility": "Qualcomm_Hsinchu_FT_Lab",
            "tester_id": "ATE_ADVANTEST_T2000_#12",
            "test_program_version": "SD8G5_CP_v2.3.1",
            "operator": "TECH_089"
        },
        "chip_information": {
            "chip_id": "SD8G5_WAF123_DIE_045",
            "product": "Snapdragon_8_Gen_5",
            "process_node": "3nm_GAA",
            "foundry": "TSMC",
            "lot_id": "LOT_2025W50_123",
            "wafer_id": "WAF_123",
            "die_coordinates": {"x": 45, "y": 12},
            "fab_completion_date": "2025-12-10"
        },
        "test_conditions": {
            "voltage": 0.78,
            "voltage_spec": {"min": 0.75, "typ": 0.80, "max": 0.85},
            "frequency_mhz": 3200,
            "temperature_celsius": 85,
            "test_duration_seconds": 42.5
        },
        "failure_summary": {
            "total_patterns_tested": 8500,
            "failing_patterns": 247,
            "fail_rate_percent": 2.9,
            "bin_code": "BIN_7_LOGIC_FAIL",
            "first_fail_pattern": "ATPG_GPU_cluster_2_pattern_1024"
        },
        "detailed_failures": [
            {
                "pattern_id": "ATPG_GPU_cluster_2",
                "pattern_type": "stuck-at",
                "fail_count": 247,
                "failing_pins": ["GPU_CLK", "GPU_VCORE_3", "GPU_DATA_BUS[15:8]"],
                "failure_category": "logic_fault",
                "error_signature": "0xA5F3C2E1"
            },
            {
                "pattern_id": "TRANSITION_GPU_ALU_3",
                "pattern_type": "transition_delay",
                "fail_count": 89,
                "failing_pins": ["GPU_COMPUTE_OUT"],
                "failure_category": "timing_fault",
                "error_signature": "0x2B7E9A04"
            }
        ],
        "timing_analysis": {
            "timing_violations": [
                {
                    "path_id": "PATH_GPU_CRITICAL_1",
                    "full_path": "GPU/COMPUTE_UNIT_2/ALU_STAGE_3/MUX_SEL_45 -> GPU/COMPUTE_UNIT_2/ALU_STAGE_3/FF_REG_89",
                    "slack_ps": -45,
                    "required_time_ps": 120,
                    "actual_time_ps": 75,
                    "violation_type": "setup",
                    "clock_domain": "GPU_CLK_3200MHz"
                }
            ]
        },
        "electrical_measurements": {
            "vdd_nominal_v": 0.80,
            "vdd_measured_v": 0.78,
            "voltage_drop_v": 0.02,
            "idd_leakage_ua": 145.3,
            "idd_active_ma": 2850,
            "idd_spec_max_ma": 3200,
            "power_consumption_mw": 2223
        },
        "spatial_info": {
            "die_position_on_wafer": {"x_mm": 45.2, "y_mm": 12.8},
            "defect_density_per_cm2": 0.12,
            "neighboring_fails": ["DIE_044", "DIE_046"]
        }
    }
    
    # Historical cases
    ate_historical = [
        {
            "event_metadata": {
                "event_id": "FT_20250820_089",
                "timestamp": "2025-08-20T10:15:33Z",
                "test_facility": "Qualcomm_Hsinchu_FT_Lab",
                "tester_id": "ATE_ADVANTEST_T2000_#08"
            },
            "chip_information": {
                "chip_id": "SD8G4_PRO_WAF089_DIE_028",
                "product": "Snapdragon_8_Gen_4_Pro",
                "process_node": "3nm_GAA",
                "foundry": "TSMC",
                "lot_id": "LOT_2025W33_089"
            },
            "failure_summary": {
                "total_patterns_tested": 8200,
                "failing_patterns": 215,
                "fail_rate_percent": 2.6,
                "bin_code": "BIN_7_LOGIC_FAIL"
            },
            "root_cause_analysis": {
                "confirmed_root_cause": "Via3_high_resistance",
                "defect_type": "CMP_non_uniformity",
                "affected_layer": "M3_VIA3_interface",
                "resistance_measured_ohm": 68.5,
                "resistance_spec_max_ohm": 30.0,
                "failure_mechanism": "Via top surface recess due to CMP over-polishing",
                "physical_location": {
                    "x_um": 2438.5,
                    "y_um": 3776.2,
                    "proximity_to_current_case_um": 12.3
                },
                "fix_implemented": {
                    "action": "Adjust_CMP_process_parameters",
                    "specific_changes": [
                        "CMP Step 12: Downforce 4.2 -> 3.8 psi",
                        "CMP Step 12: Slurry flow 210 -> 195 ml/min",
                        "CMP Step 12: Polish time 45 -> 42 seconds"
                    ],
                    "equipment": "Applied_Materials_Reflexion_CMP_Tool_#2",
                    "validation_result": "Yield improved from 94.2% to 97.1%"
                },
                "resolution_timeline": {
                    "detection_date": "2025-08-20",
                    "fa_completion_date": "2025-08-22",
                    "fix_implementation_date": "2025-08-24",
                    "validation_completion_date": "2025-08-25",
                    "total_days": 5
                },
                "yield_impact": {
                    "affected_lots": 8,
                    "affected_wafers": 184,
                    "total_die_loss": 3680,
                    "estimated_cost_usd": 1850000,
                    "yield_drop_percent": -3.2
                }
            },
            "similarity_score": {
                "overall": 0.87,
                "feature_similarity": {
                    "defect_type": 1.0,
                    "spatial_proximity": 0.95,
                    "electrical_signature": 0.82,
                    "timing_pattern": 0.78,
                    "process_node": 1.0
                }
            }
        },
        {
            "event_metadata": {
                "event_id": "FT_20250615_034",
                "timestamp": "2025-06-15T16:42:19Z",
                "test_facility": "Qualcomm_Hsinchu_FT_Lab"
            },
            "chip_information": {
                "chip_id": "SD8G4_WAF067_DIE_112",
                "product": "Snapdragon_8_Gen_4",
                "process_node": "3nm_GAA",
                "foundry": "TSMC",
                "lot_id": "LOT_2025W24_067"
            },
            "failure_summary": {
                "total_patterns_tested": 8100,
                "failing_patterns": 178,
                "fail_rate_percent": 2.2,
                "bin_code": "BIN_7_LOGIC_FAIL"
            },
            "root_cause_analysis": {
                "confirmed_root_cause": "FinFET_channel_width_variation",
                "defect_type": "Lithography_OPC_model_inaccuracy",
                "affected_layer": "Active_layer_FinFET",
                "fix_implemented": {
                    "action": "Update_lithography_OPC_model",
                    "specific_changes": [
                        "EUV litho: OPC model v3.2 -> v3.3",
                        "Added corner correction for GPU dense regions"
                    ],
                    "validation_result": "Yield improved from 95.8% to 96.4%"
                },
                "resolution_timeline": {
                    "total_days": 12
                }
            },
            "similarity_score": {
                "overall": 0.65,
                "feature_similarity": {
                    "defect_type": 0.3,
                    "spatial_proximity": 0.72,
                    "electrical_signature": 0.68,
                    "timing_pattern": 0.85,
                    "process_node": 1.0
                }
            }
        }
    ]
    
    # DFT Diagnosis data (from 02_DFT_Scan_Chain_Diagnosis.md)
    dft_data = {
        "diagnosis_metadata": {
            "event_id": "FT_20251215_001",
            "diagnosis_tool": "Synopsys_TetraMAX_v2024.12",
            "diagnosis_timestamp": "2025-12-15T15:45:22Z",
            "diagnosis_runtime_minutes": 38.5,
            "engineer": "John_Chen",
            "netlist_version": "SD8G5_GPU_netlist_v3.2.1"
        },
        "scan_chain_configuration": {
            "total_scan_chains": 256,
            "analyzed_chain_id": "CHAIN_GPU_15",
            "chain_length_cells": 8500,
            "chain_domain": "GPU_COMPUTE_UNIT_2",
            "clock_domain": "GPU_CLK"
        },
        "suspect_cells_detailed": [
            {
                "cell_id": "CELL_001",
                "cell_name": "GPU_COMPUTE_UNIT_2/ALU_3/MUX_SEL_45",
                "cell_type": "NAND2_X2",
                "library_cell": "tsmc3nm_stdcells_rvt",
                "location": {
                    "x_um": 2450.3,
                    "y_um": 3780.7,
                    "layer": "M3_metal",
                    "placement_site": "SITE_12450"
                },
                "fault_model": {
                    "primary_fault": "stuck-at-1",
                    "secondary_fault": "transition_delay_fall",
                    "fault_site": "output_pin_Y",
                    "detection_pattern": "ATPG_GPU_cluster_2_pattern_1024"
                },
                "confidence_metrics": {
                    "diagnosis_confidence": 0.87,
                    "fault_equivalence_class_size": 3,
                    "unique_failing_vectors": 247,
                    "pass_fail_ratio": 0.029
                },
                "physical_analysis": {
                    "metal_layers_used": ["M1", "M2", "M3"],
                    "via_count": {"via1": 2, "via2": 3, "via3": 2},
                    "critical_via": {
                        "via_id": "VIA3_GPU_2450_3780",
                        "via_type": "VIA3",
                        "via_size_nm": 24,
                        "via_resistance_spec_ohm": 30,
                        "via_resistance_estimated_ohm": 68
                    }
                }
            },
            {
                "cell_id": "CELL_002",
                "cell_name": "GPU_COMPUTE_UNIT_2/ALU_3/FF_REG_89",
                "cell_type": "DFF_X4",
                "library_cell": "tsmc3nm_stdcells_rvt",
                "location": {
                    "x_um": 2451.2,
                    "y_um": 3782.1,
                    "layer": "M2_metal",
                    "placement_site": "SITE_12451"
                },
                "fault_model": {
                    "primary_fault": "transition_delay_rise",
                    "secondary_fault": "setup_time_violation",
                    "fault_site": "clock_pin_CK",
                    "detection_pattern": "TRANSITION_GPU_ALU_3_pattern_2048"
                },
                "confidence_metrics": {
                    "diagnosis_confidence": 0.72,
                    "fault_equivalence_class_size": 7,
                    "unique_failing_vectors": 89,
                    "pass_fail_ratio": 0.010
                },
                "physical_analysis": {
                    "metal_layers_used": ["M1", "M2"],
                    "via_count": {"via1": 3, "via2": 2},
                    "critical_via": {
                        "via_id": "VIA2_GPU_2451_3782",
                        "via_type": "VIA2",
                        "via_size_nm": 26,
                        "via_resistance_spec_ohm": 25,
                        "via_resistance_estimated_ohm": 42
                    }
                }
            }
        ],
        "spatial_correlation_analysis": {
            "suspect_cell_proximity": {
                "cell_1_to_cell_2_distance_um": 2.1,
                "shared_metal_layers": ["M2", "M3"],
                "shared_power_rail": "VDD_GPU_VCORE_3",
                "potential_common_defect": "Via3_layer_systematic_issue"
            }
        }
    }
    
    # Fab Process data (from 03_Fab_Process_Yield_Data.md)
    fab_data = {
        "lot_information": {
            "lot_id": "LOT_2025W50_123",
            "product": "Snapdragon_8_Gen_5",
            "foundry": "TSMC",
            "fab_location": "Fab_15B_Hsinchu",
            "process_node": "N3E_3nm_GAA",
            "technology": "FinFET_GAA_EUV",
            "lot_start_date": "2025-11-20",
            "lot_completion_date": "2025-12-10",
            "total_process_days": 20,
            "total_wafers": 25
        },
        "critical_process_steps": [
            {
                "step_id": "STEP_012_CMP_VIA3",
                "step_name": "CMP_Polish_Via3_Layer",
                "equipment": "Applied_Materials_Reflexion_CMP_#02",
                "timestamp": "2025-12-05T14:30:00Z",
                "parameters": {
                    "downforce_psi": 4.2,
                    "table_rotation_rpm": 93,
                    "slurry_flow_ml_min": 210,
                    "polish_time_sec": 45
                },
                "quality_metrics": {
                    "removal_rate_angstrom_min": 3250,
                    "within_wafer_uniformity_percent": 3.8,
                    "uniformity_spec_percent": 3.0,
                    "result": "MARGINAL"
                },
                "anomaly_detected": {
                    "issue": "High_within_wafer_non_uniformity",
                    "severity": "MEDIUM",
                    "affected_region": "wafer_edge_and_die_quadrant_NE",
                    "root_cause_hypothesis": "CMP_pad_wear_uneven",
                    "corrective_action_taken": "None_at_time_of_processing"
                }
            }
        ],
        "wafer_acceptance_test": {
            "wat_timestamp": "2025-12-08T09:00:00Z",
            "electrical_parameters": {
                "via3_resistance_mean_ohm": 32.5,
                "via3_resistance_std_ohm": 8.2,
                "via3_resistance_spec_max_ohm": 30.0,
                "via3_resistance_cp": 0.98,
                "via3_resistance_cpk": 0.85
            },
            "result": "PASS_WITH_CAUTION",
            "concerns": [
                "Via3 resistance mean (32.5Ω) exceeds spec (30Ω)",
                "High standard deviation (8.2Ω) indicates process variation"
            ]
        }
    }
    
    return ate_current, ate_historical, dft_data, fab_data


def main():
    """Main execution function for the Qualcomm demo"""
    print("\n" + "="*80)
    print("SEMICONDUCTOR POST-SILICON ROOT CAUSE ANALYZER")
    print("Knowledge Graph Layer - Qualcomm Interview Demo")
    print("="*80)
    
    # Create demo data
    print("\n[1] Creating demo data from uploaded documents...")
    ate_current, ate_historical, dft_data, fab_data = create_demo_data()
    
    # Initialize analyzer
    print("[2] Initializing Knowledge Graph analyzer...")
    analyzer = SemiconductorRootCauseAnalyzer()
    
    # Load data
    print("[3] Loading data into Knowledge Graph...")
    analyzer.load_data(ate_current, ate_historical, dft_data, fab_data)
    
    # Run analysis
    print("[4] Running root cause analysis...")
    output = analyzer.analyze()
    
    # Print report
    analyzer.print_analysis_report(output)
    
    # Return output for downstream processing (Bayesian layer)
    print("\n[5] Analysis complete. Output ready for Bayesian inference layer.")
    
    return output


if __name__ == "__main__":
    result = main()
    
    # Export as JSON for downstream layers
    print("\n" + "-"*80)
    print("JSON OUTPUT (for Bayesian Layer Integration):")
    print("-"*80)
    print(json.dumps(result, indent=2, default=str))
