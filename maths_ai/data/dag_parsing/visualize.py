import networkx as nx
import matplotlib.pyplot as plt
from networkx.drawing.nx_pydot import graphviz_layout

def visualize_dag(nodes_dict, edges, output_path="dag_output.png"):
    """
    nodes_dict: dict {hash: ASTNode}
    edges: list of (parent_hash, child_hash)
    output_path: str, where to save the image
    """
    G = nx.DiGraph()
    mapping = {}
    
    # Add nodes with their labels
    for i, (h, node) in enumerate(nodes_dict.items()):
        mapping[h] = i
        label = node.type_name
        if node.value:
            label += f"({node.value})"
        G.add_node(i, label=label)
        
    # Add edges
    for u, v in edges:
        G.add_edge(mapping[u], mapping[v])

    plt.figure(figsize=(12, 10))
    
    # Try using hierarchical layout if dealing with DAG
    try:
        pos = graphviz_layout(G, prog="dot")
    except ImportError:
        # Fallback to kamada_kawai if graphviz/pydot are not installed
        pos = nx.kamada_kawai_layout(G)
        
    labels = nx.get_node_attributes(G, 'label')
    
    nx.draw(G, pos, with_labels=True, labels=labels, 
            node_color='lightblue', edge_color='gray', 
            node_size=2000, font_size=10, 
            arrows=True, arrowstyle='-|>', arrowsize=15)
            
    plt.title("Lean State DAG")
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()
    
    print(f"Visualization saved to {output_path}")
