import os
import pandas as pd
import torch
from torch_geometric.data import Data

def load_twibot_data(data_dir):
    print("Loading datasets...")
    
    label_path = os.path.join(data_dir, 'label.csv')
    split_path = os.path.join(data_dir, 'split.csv')
    edge_path = os.path.join(data_dir, 'edge.csv')
    user_info_path = os.path.join(data_dir, 'user_info.pt')
    
    # 1. Load users and mappings
    labels_df = pd.read_csv(label_path)
    splits_df = pd.read_csv(split_path)
    
    user_id_to_idx = {uid: idx for idx, uid in enumerate(labels_df['id'])}
    
    # human = 0, bot = 1
    y = torch.tensor([1 if label == 'bot' else 0 for label in labels_df['label']], dtype=torch.long)
    
    split_dict = dict(zip(splits_df['id'], splits_df['split']))
    
    train_mask = torch.zeros(len(labels_df), dtype=torch.bool)
    val_mask = torch.zeros(len(labels_df), dtype=torch.bool)
    test_mask = torch.zeros(len(labels_df), dtype=torch.bool)
    
    for idx, uid in enumerate(labels_df['id']):
        s = split_dict.get(uid, 'train')
        if s == 'train':
            train_mask[idx] = True
        elif s == 'val':
            val_mask[idx] = True
        elif s == 'test':
            test_mask[idx] = True
            
    # 2. Load embeddings
    try:
        x_users = torch.load(user_info_path)
        if hasattr(x_users, 'float'):
            x_users = x_users.float()
        elif isinstance(x_users, dict):
            # Fallback if the user_info is a dictionary
            keys = list(x_users.keys())
            vec_shape = x_users[keys[0]].shape[0] if len(x_users[keys[0]].shape) > 0 else 768
            x_users_tensor = torch.zeros((len(labels_df), vec_shape))
            for i, uid in enumerate(labels_df['id']):
                if uid in x_users:
                    x_users_tensor[i] = x_users[uid]
            x_users = x_users_tensor
    except Exception as e:
        print("Fallback to simulated embeddings: ", e)
        x_users = torch.rand((len(labels_df), 768))
        
    num_users = len(labels_df)
    
    # 3. Load edges
    print("Parsing edge properties...")
    edges_df = pd.read_csv(edge_path)
    
    next_idx = num_users
    src_indices = []
    tgt_indices = []
    
    for src, tgt in zip(edges_df['source_id'], edges_df['target_id']):
        if src not in user_id_to_idx:
            user_id_to_idx[src] = next_idx
            next_idx += 1
        if tgt not in user_id_to_idx:
            user_id_to_idx[tgt] = next_idx
            next_idx += 1
            
        src_indices.append(user_id_to_idx[src])
        tgt_indices.append(user_id_to_idx[tgt])
        
    edge_index = torch.tensor([src_indices, tgt_indices], dtype=torch.long)
    
    num_total_nodes = next_idx
    if num_total_nodes > num_users:
        x_tweets = torch.zeros((num_total_nodes - num_users, x_users.shape[1]))
        x = torch.cat([x_users, x_tweets], dim=0)
        
        y_tweets = torch.zeros(num_total_nodes - num_users, dtype=torch.long) - 1
        y = torch.cat([y, y_tweets], dim=0)
        
        mask_tweets = torch.zeros(num_total_nodes - num_users, dtype=torch.bool)
        train_mask = torch.cat([train_mask, mask_tweets], dim=0)
        val_mask = torch.cat([val_mask, mask_tweets], dim=0)
        test_mask = torch.cat([test_mask, mask_tweets], dim=0)
    else:
        x = x_users
        
    data = Data(x=x, edge_index=edge_index, y=y, 
                train_mask=train_mask, val_mask=val_mask, test_mask=test_mask)
                
    return data, user_id_to_idx
