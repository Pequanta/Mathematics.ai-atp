rainimport json
import os
import sys

from dag_handle import DAG_Representation
from visualize import visualize_dag

DATASET_PATH = "maths_ai/data/raw_data/datasets/data.json"

def main():
    if not os.path.exists(DATASET_PATH):
        print(f"Error: {DATASET_PATH} not found.")
        sys.exit(1)

    with open(DATASET_PATH, 'r') as f:
        data = json.load(f)
        
    if not data:
        print("Dataset is empty.")
        sys.exit(0)

    # Use the first example
    example = data[0]
    
    print("Processing theorem:", example.get('full_name'))
    
    state_str = example.get('state', '')
    if not state_str:
        print("No state found in example.")
        sys.exit(1)
        
    dag_rep = DAG_Representation()
    
    # 1. Build DAG Proofs to Goals
    nodes, edges = dag_rep.build_dag_proofs_to_goals(state_str)
    print(f"Proofs to Goals DAG: {len(nodes)} nodes, {len(edges)} edges.")
    visualize_dag(nodes, edges, "dag_proofs_to_goals.png")
    
    # 2. Build DAG Goals to Proofs
    nodes2, edges2 = dag_rep.build_dag_goals_to_proofs(state_str)
    print(f"Goals to Proofs DAG: {len(nodes2)} nodes, {len(edges2)} edges.")
    visualize_dag(nodes2, edges2, "dag_goals_to_proofs.png")

if __name__ == "__main__":
    main()
