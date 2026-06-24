import torch
from torch_geometric.explain import Explainer, GNNExplainer

def explain_node(model, data, node_idx):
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
    
    if explanation.node_mask is not None:
        feature_importance = explanation.node_mask[node_idx]
        top_k = torch.topk(feature_importance, 5)
        print("Top 5 important features for this prediction:")
        
        feature_names = getattr(data, 'feature_names', None)
        
        for idx_val, w_val in zip(top_k.indices.tolist(), top_k.values.tolist()):
            f_name = feature_names[idx_val] if feature_names and idx_val < len(feature_names) else f"Idx {idx_val}"
            print(f"  - {f_name} (weight: {w_val:.4f})")

    if explanation.edge_mask is not None:
        edge_mask = explanation.edge_mask
        top_k_edges = torch.topk(edge_mask, 5)
        source_nodes = data.edge_index[0, top_k_edges.indices]
        print(f"Top 5 influential neighbors mapping to this node: {source_nodes.tolist()}")

    return explanation
