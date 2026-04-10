import torch
from torch_geometric.explain import Explainer, GNNExplainer

def explain_node(model, data, node_idx):
    """
    Examines the model's prediction for a specific node using GNNExplainer
    to highlight the most important features and neighborhood edges.
    """
    explainer = Explainer(
        model=model,
        algorithm=GNNExplainer(epochs=200),
        explanation_type='model',
        node_mask_type='attributes',
        edge_mask_type='object',
        model_config=dict(
            mode='multiclass_classification',
            task_level='node',
            return_type='raw',
        ),
    )
    
    print(f"Generating explanation for Node {node_idx}...")
    explanation = explainer(data.x, data.edge_index, index=node_idx)
    
    print("\n--- Explanation Results ---")
    
    # Top influential features
    if explanation.node_mask is not None:
        feature_importance = explanation.node_mask[node_idx]
        top_k_features = torch.topk(feature_importance, 5)
        print(f"Top 5 important features (indices): {top_k_features.indices.tolist()}")
        print(f"Top 5 important features (weights): {top_k_features.values.tolist()}")

    # Top influential edges
    if explanation.edge_mask is not None:
        edge_mask = explanation.edge_mask
        top_k_edges = torch.topk(edge_mask, 5)
        source_nodes = data.edge_index[0, top_k_edges.indices]
        print(f"Top 5 influential neighbors mapping to this node: {source_nodes.tolist()}")
        print(f"Edge weights: {top_k_edges.values.tolist()}")

    return explanation
