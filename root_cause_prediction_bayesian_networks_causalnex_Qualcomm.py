# -*- coding: utf-8 -*-
"""
Created on Sat Jan 17 01:21:05 2026

@author: vinsent825
"""





import pandas as pd
import numpy as np
import json
from causalnex.structure import StructureModel
from causalnex.network import BayesianNetwork
from causalnex.inference import InferenceEngine
from typing import Dict, List, Any




# =============================================================================
# SECTION 1: Upstream Data Ingestion (KG Layer Output)
# =============================================================================

def load_upstream_kg_data() -> Dict[str, Any]:
    """
    Returns structured data for Event: FT_20251215_001.
    States are discretized: 0=Low/Pass/Good, 1=Medium/Slight/Marginal, 2=High/Fail/Poor.
    
    IMPORTANT: 
    - Via_Resistance is the TARGET variable to infer, NOT evidence
    - CMP_Uniformity from Fab is treated as soft evidence (optional)
    - Only ATE/DFT direct observations are hard evidence
    """
    return {
        "event_id": "FT_20251215_001",
        "chip_info": {
            "product": "Snapdragon_8_Gen_5",
            "process_node": "3nm_GAA",
            "lot_id": "LOT_2025W50_123"
        },
        "evidence": {
            # === Hard Evidence (ATE/DFT Direct Observations) ===
            "Scan_Fail": 1,          # Observation: Fail
            "Timing_Violation": 2,   # Observation: Fail (-45ps slack)
            "Voltage_Drop": 1        # Observation: Slight Drop (0.02V measured)
            # === NOT included as evidence (to be inferred) ===
            
        },
        "fab_observations": {
           
            "cmp_uniformity_percent": 3.8,
            "cmp_uniformity_spec": 3.0,
            "via_resistance_wat_ohm": 32.5,
            "via_resistance_spec_ohm": 30.0
        }
    }

# =============================================================================
# SECTION 2: Bayesian Network Construction
# =============================================================================

def build_semiconductor_bn() -> BayesianNetwork:
    """
    Constructs the DAG and CPTs based on semiconductor domain knowledge.
    """
    sm = StructureModel()
    
    # Define Causal Relationships from Domain Knowledge
    sm.add_edges_from([
        ("Process_Variation", "CMP_Uniformity"),
        ("Process_Variation", "Barrier_Quality"),
        ("CMP_Uniformity", "Via_Resistance"),
        ("Barrier_Quality", "Via_Resistance"),
        ("Via_Resistance", "Voltage_Drop"),
        ("Via_Resistance", "Timing_Violation"),
        ("Voltage_Drop", "Logic_Fault"),
        ("Timing_Violation", "Logic_Fault"),
        ("Logic_Fault", "Scan_Fail")
    ])

    bn = BayesianNetwork(sm)

    # Initialize Node States based on Schema
    # States: 0, 1, 2 (discretized levels of severity or measurement)
    node_states = {
        "Process_Variation": [0, 1, 2],
        "CMP_Uniformity": [0, 1, 2],
        "Barrier_Quality": [0, 1],
        "Via_Resistance": [0, 1, 2],
        "Voltage_Drop": [0, 1, 2],
        "Timing_Violation": [0, 1, 2],
        "Logic_Fault": [0, 1, 2],
        "Scan_Fail": [0, 1]
    }
    
    # Generate Synthetic Dataset mirroring CPT probabilities
    def generate_training_data(n=10000):
        np.random.seed(42)
        
        # Prior: Process_Variation (Low=0.6, Med=0.3, High=0.1)
        pv = np.random.choice([0, 1, 2], p=[0.60, 0.30, 0.10], size=n)
        
        # Prior: Barrier_Quality (Good=0.85, Defective=0.15)
        barrier = np.random.choice([0, 1], p=[0.85, 0.15], size=n)
        
        cmp = []
        via_r = []
        for i, v in enumerate(pv):
            # CMP_Uniformity | Process_Variation
           
            if v == 0:    # PV=Low
                c = np.random.choice([0, 1, 2], p=[0.88, 0.10, 0.02])
            elif v == 1:  # PV=Medium
                c = np.random.choice([0, 1, 2], p=[0.30, 0.45, 0.25])
            else:         # PV=High
                c = np.random.choice([0, 1, 2], p=[0.05, 0.20, 0.75])
                
            cmp.append(c)
            
            # Via_Resistance | CMP_Uniformity, Barrier_Quality 
            b = barrier[i]
            if c == 0 and b == 0:    # CMP=Good, Barrier=Good
                vr = np.random.choice([0, 1, 2], p=[0.97, 0.025, 0.005])
            elif c == 0 and b == 1:  # CMP=Good, Barrier=Defective
                vr = np.random.choice([0, 1, 2], p=[0.70, 0.22, 0.08])
            elif c == 1 and b == 0:  # CMP=Medium, Barrier=Good
                vr = np.random.choice([0, 1, 2], p=[0.65, 0.28, 0.07])
            elif c == 1 and b == 1:  # CMP=Medium, Barrier=Defective
                vr = np.random.choice([0, 1, 2], p=[0.35, 0.40, 0.25])
            elif c == 2 and b == 0:  # CMP=Poor, Barrier=Good
                vr = np.random.choice([0, 1, 2], p=[0.05, 0.10, 0.85])
            else:                    # CMP=Poor, Barrier=Defective
                vr = np.random.choice([0, 1, 2], p=[0.01, 0.04, 0.95])
            via_r.append(vr)
        
        cmp = np.array(cmp)
        via_r = np.array(via_r)
        
        # Voltage_Drop | Via_Resistance
       
        voltage_drop = []
        for vr in via_r:
            if vr == 0:    # Via_Resistance=Low
                vd = np.random.choice([0, 1, 2], p=[0.94, 0.05, 0.01])
            elif vr == 1:  # Via_Resistance=Medium 
                vd = np.random.choice([0, 1, 2], p=[0.15, 0.70, 0.15])
            else:          # Via_Resistance=High
                vd = np.random.choice([0, 1, 2], p=[0.05, 0.55, 0.40])
            voltage_drop.append(vd)
        
        # Timing_Violation | Via_Resistance 
        timing_violation = []
        for vr in via_r:
            if vr == 0:    # Via_Resistance=Low 
                tv = np.random.choice([0, 1, 2], p=[0.92, 0.06, 0.02])
            elif vr == 1:  # Via_Resistance=Medium 
                tv = np.random.choice([0, 1, 2], p=[0.55, 0.33, 0.12])
            else:          # Via_Resistance=High 
                tv = np.random.choice([0, 1, 2], p=[0.03, 0.12, 0.85])
            timing_violation.append(tv)
        
        # Logic_Fault | Voltage_Drop, Timing_Violation
        voltage_drop = np.array(voltage_drop)
        timing_violation = np.array(timing_violation)
        logic_fault = np.maximum(voltage_drop, timing_violation) 
        
        # Scan_Fail | Logic_Fault
        scan_fail = np.array([1 if lf > 0 else np.random.choice([0, 1], p=[0.95, 0.05]) 
                              for lf in logic_fault])
        
        df = pd.DataFrame({
            "Process_Variation": pv,
            "CMP_Uniformity": cmp,
            "Barrier_Quality": barrier,
            "Via_Resistance": via_r,
            "Voltage_Drop": voltage_drop,
            "Timing_Violation": timing_violation,
            "Logic_Fault": logic_fault,
            "Scan_Fail": scan_fail
        })
        return df

    # Fit CPDs using BayesianEstimator with K2 Prior
    train_df = generate_training_data()
    bn.fit_node_states(train_df)
    bn.fit_cpds(train_df, method="BayesianEstimator", bayes_prior="K2")
    
    return bn

# =============================================================================
# SECTION 3: Inference and Evidence Propagation
# =============================================================================

class BayesianInferenceLayer:
    def __init__(self):
        self.bn = build_semiconductor_bn()
        self.ie = InferenceEngine(self.bn)

    def analyze(self, upstream_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Calculates posterior probabilities for root causes given ATE evidence.
        Returns detailed breakdown for downstream Neuro-Symbolic layer.
        """
        event_id = upstream_data["event_id"]
        evidence = upstream_data["evidence"]
        
        # Propagation of ATE/DFT/Fab Evidence
        updated_beliefs = self.ie.query(evidence)
        
        # Extract all posterior probabilities
        via_high_prob = updated_beliefs["Via_Resistance"][2]
        via_medium_prob = updated_beliefs["Via_Resistance"][1]
        cmp_poor_prob = updated_beliefs["CMP_Uniformity"][2]
        cmp_medium_prob = updated_beliefs["CMP_Uniformity"][1]
        process_var_high = updated_beliefs["Process_Variation"][2]
        
        # Determine confidence level based on probability
        if via_high_prob >= 0.75:
            confidence_level = "HIGH"
        elif via_high_prob >= 0.50:
            confidence_level = "MEDIUM"
        else:
            confidence_level = "LOW"
        
        return {
            "event_id": event_id,
            "inference_timestamp": "2026-01-17T00:20:00Z",
            "inference_results": {
                "primary_root_cause": "Via3_high_resistance",
                "posterior_probability": round(via_high_prob, 4),
                "confidence_level": confidence_level,
                "causal_mechanism": "CMP_non_uniformity causing via top recess",
                "contributing_factor": "CMP_Uniformity_Poor",
                "factor_probability": round(cmp_poor_prob, 4)
            },
            "full_posterior_distribution": {
                "Via_Resistance": {
                    "Low": round(updated_beliefs["Via_Resistance"][0], 4),
                    "Medium": round(via_medium_prob, 4),
                    "High": round(via_high_prob, 4)
                },
                "CMP_Uniformity": {
                    "Good": round(updated_beliefs["CMP_Uniformity"][0], 4),
                    "Medium": round(cmp_medium_prob, 4),
                    "Poor": round(cmp_poor_prob, 4)
                },
                "Process_Variation": {
                    "Low": round(updated_beliefs["Process_Variation"][0], 4),
                    "Medium": round(updated_beliefs["Process_Variation"][1], 4),
                    "High": round(process_var_high, 4)
                }
            },
            "supporting_evidence": {
                "voltage_drop": "0.02V (Slight)",
                "timing_violation": "-45ps (Fail)",
                "via_resistance_wat": "32.5Ω > 30Ω spec",
                "cmp_uniformity_fab": "3.8% > 3.0% spec"
            },
            "evidence_used": evidence
        }

# =============================================================================
# SECTION 4: Main Execution
# =============================================================================

def main():
    print("=" * 80)
    print("QUALCOMM POST-SILICON RCA: BAYESIAN INFERENCE LAYER DEMO")
    print("=" * 80)

    # 1. Load Upstream Data
    kg_output = load_upstream_kg_data()
    print(f"\n[Bayesian Layer] Processing Event: {kg_output['event_id']}")
    print(f"[Bayesian Layer] Evidence Observed:")
    for key, val in kg_output["evidence"].items():
        state_map = {0: "Good/Low", 1: "Medium/Marginal", 2: "Poor/High/Fail"}
        print(f"    - {key}: {state_map.get(val, val)}")

    # 2. Run Inference
    print("\n[Bayesian Layer] Running belief propagation...")
    analyzer = BayesianInferenceLayer()
    result = analyzer.analyze(kg_output)

    # 3. Report Results
    print("\n" + "-" * 80)
    print("INFERENCE RESULTS")
    print("-" * 80)
    inf = result["inference_results"]
    print(f"\n  Primary Root Cause: {inf['primary_root_cause']}")
    print(f"  Posterior Probability: {inf['posterior_probability']:.4f}")
    print(f"  Confidence Level: {inf['confidence_level']}")
    print(f"\n  Causal Mechanism: {inf['causal_mechanism']}")
    print(f"  Contributing Factor: {inf['contributing_factor']}")
    print(f"  Factor Probability: {inf['factor_probability']:.4f}")
    
    print("\n" + "-" * 80)
    print("FULL POSTERIOR DISTRIBUTION")
    print("-" * 80)
    for node, dist in result["full_posterior_distribution"].items():
        print(f"\n  {node}:")
        for state, prob in dist.items():
            bar = "█" * int(prob * 20)
            print(f"    {state:8s}: {prob:.4f} {bar}")

    # 4. JSON Output for Downstream (Neuro-Symbolic Layer)
    print("\n" + "=" * 80)
    print("JSON OUTPUT (for Neuro-Symbolic / LTN Layer Integration):")
    print("=" * 80)
    print(json.dumps(result, indent=2))
    
    return result

if __name__ == "__main__":
    main()
