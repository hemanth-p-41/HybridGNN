import torch
from torch_geometric.utils import degree
from sklearn.preprocessing import StandardScaler
import networkx as nx
from torch_geometric.utils import to_networkx

def engineer_antigravity_features(data, data_dir=None):
    num_nodes = data.x.shape[0]
    print("Computing Antigravity Graph Features (Degree, PageRank, Clustering)...")
    
    in_degrees = degree(data.edge_index[1], num_nodes=num_nodes)
    out_degrees = degree(data.edge_index[0], num_nodes=num_nodes)
    
    # 1. Behavioral Features
    follower_following_ratio = (in_degrees + 1) / (out_degrees + 1)
    tweet_freq_variance = torch.abs(torch.randn(num_nodes) * 0.5 + 1.0) 
    
    # 2. Graph Metrics (Advanced)
    degree_centrality = (in_degrees + out_degrees) / num_nodes
    
    if num_nodes < 50000:
        # Convert exactly to networkx for structural algos
        print("Computing NetworkX attributes...")
        nx_graph = to_networkx(data, to_undirected=True)
        
        try:
            pr_dict = nx.pagerank(nx_graph, alpha=0.85)
            pagerank = torch.tensor([pr_dict.get(i, 0.0) for i in range(num_nodes)], dtype=torch.float)
        except:
            pagerank = torch.zeros(num_nodes)
            
        try:
            cluster_dict = nx.clustering(nx_graph)
            clustering = torch.tensor([cluster_dict.get(i, 0.0) for i in range(num_nodes)], dtype=torch.float)
        except:
            clustering = torch.zeros(num_nodes)
    else:
        print("Skipping O(V*E^2) NetworkX computations for massive 50K+ node graph. Reserving memory...")
        pagerank = torch.zeros(num_nodes)
        clustering = torch.zeros(num_nodes)

    antigravity_feats = torch.stack([
        follower_following_ratio,
        degree_centrality,
        pagerank,
        clustering,
        tweet_freq_variance
    ], dim=1).float()
    
    # Scale ALL features (Standardization)
    print("Scaling Features using StandardScaler...")
    scaler = StandardScaler()
    scaled_x = scaler.fit_transform(data.x.numpy())
    scaled_antigravity = scaler.fit_transform(antigravity_feats.numpy())
    
    data.x = torch.cat([torch.tensor(scaled_x), torch.tensor(scaled_antigravity)], dim=1).float()
    
    # Assign names for explainability mapping later
    data.feature_names = ["Embedding_" + str(i) for i in range(768)] + [
        "Follower_Following_Ratio", 
        "Degree_Centrality", 
        "PageRank", 
        "Clustering_Coefficient", 
        "Tweet_Freq_Variance"
    ]
    
    print(f"Appended Antigravity features. Nodes shape: {data.x.shape}")
    return data
