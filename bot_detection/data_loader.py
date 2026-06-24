import sys
import os
import pandas as pd
import torch
import types
from torch_geometric.data import Data
import pandas.core.indexes.base as base_index

# 1. FIX: BlockPlacement & ModuleNotFoundError mapping for Pandas 1.x compatibility natively
mock_numeric = types.ModuleType('pandas.core.indexes.numeric')
mock_numeric.Int64Index = base_index.Index
mock_numeric.NumericIndex = base_index.Index
sys.modules['pandas.core.indexes.numeric'] = mock_numeric

import pandas.core.internals.blocks as blk
orig_nb = blk.new_block
def patched_nb(values, placement, ndim=None, refs=None):
    from pandas._libs.internals import BlockPlacement
    if isinstance(placement, slice):
        placement = BlockPlacement(placement)
    return orig_nb(values, placement=placement, ndim=ndim, refs=refs)
blk.new_block = patched_nb

def load_twibot_data(data_dir):
    print("Loading datasets...")
    
    label_path = os.path.join(data_dir, 'label.csv')
    split_path = os.path.join(data_dir, 'split.csv')
    edge_path = os.path.join(data_dir, 'edge.csv')
    user_info_path = os.path.join(data_dir, 'user_info.pt')
    
    # Load users and mappings
    labels_df = pd.read_csv(label_path)
    splits_df = pd.read_csv(split_path)
    
    # Expand dataset tightly with Twibot-22 overlapping logic
    twibot22_label_path = os.path.join(data_dir, '..', 'data', 'Twibot-22', 'label_new.json')
    twibot22_split_path = os.path.join(data_dir, '..', 'data', 'Twibot-22', 'split_new.json')
    twibot22_edge_path = os.path.join(data_dir, '..', 'data', 'Twibot-22', 'edge_new.json')
    
    t22_added = 0
    res = torch.load(user_info_path, weights_only=False, map_location='cpu')
    uid_map = res.get('uid_to_user_index', {})

    if os.path.exists(twibot22_label_path):
        import json
        with open(twibot22_label_path, 'r') as f:
            t22_labels = json.load(f)
        
        # Merge overlapping items directly into labels_df structures organically
        existing_uids = set(labels_df['id'])
        extra_rows = []
        for uid, lbl in t22_labels.items():
            if uid in uid_map and uid not in existing_uids:
                extra_rows.append({'id': uid, 'label': lbl})
                t22_added += 1
                
        if extra_rows:
            labels_df = pd.concat([labels_df, pd.DataFrame(extra_rows)], ignore_index=True)
            print(f"Dynamically injected {t22_added} overlapping Twibot-22 users to expand Dataset Accuracy.")
    
    # NEW logic: Add the remaining 2 lakh users from TwiBot-20 (Support nodes without labels)
    existing_uids = set(labels_df['id'])
    support_rows = []
    
    for uid in uid_map.keys():
        if uid not in existing_uids:
            support_rows.append({'id': uid, 'label': 'unknown'})
            
    if support_rows:
        labels_df = pd.concat([labels_df, pd.DataFrame(support_rows)], ignore_index=True)
        print(f"Injected {len(support_rows)} unlabeled support users to enable full graph topology (~2 lakh users).")
    
    user_id_to_idx = {uid: idx for idx, uid in enumerate(labels_df['id'])}
    
    # Labels (human = 0, bot = 1, unknown = -1 for masking)
    y_list = []
    for label in labels_df['label']:
        if label == 'bot': y_list.append(1)
        elif label == 'human': y_list.append(0)
        else: y_list.append(-1)
    y = torch.tensor(y_list, dtype=torch.long)
    
    # Class Distribution Print
    print(f"Class Distribution: Human={torch.sum(y==0).item()}, Bot={torch.sum(y==1).item()}, Unlabeled Context Nodes={torch.sum(y==-1).item()}")
    
    split_dict = dict(zip(splits_df['id'], splits_df['split']))
    
    # Merge Twibot-22 mapping splits carefully
    if os.path.exists(twibot22_split_path):
        with open(twibot22_split_path, 'r') as f:
            t22_splits_raw = json.load(f)
        for s_type, uids in t22_splits_raw.items():
            for uid in uids:
                if uid not in split_dict:
                    split_dict[uid] = s_type

    train_mask = torch.zeros(len(labels_df), dtype=torch.bool)
    val_mask = torch.zeros(len(labels_df), dtype=torch.bool)
    test_mask = torch.zeros(len(labels_df), dtype=torch.bool)
    
    for idx, uid in enumerate(labels_df['id']):
        s = split_dict.get(uid, 'train')
        if s == 'train': train_mask[idx] = True
        elif s == 'val': val_mask[idx] = True
        elif s == 'test': test_mask[idx] = True
            
    # Load embeddings naturally
    if isinstance(res, dict) and 'user_text_feats' in res and 'uid_to_user_index' in res:
        full_feats = res['user_text_feats'].float()
        
        x_users = torch.zeros((len(labels_df), 768))
        for i, uid in enumerate(labels_df['id']):
            if uid in uid_map:
                x_users[i] = full_feats[uid_map[uid]]
            else:
                x_users[i] = torch.zeros(768)
        print(f"Loaded user embeddings from dict. Shape: {x_users.shape}")
    else:
        # Unexpected tensor shape, assign dummy
        print("Warning: Expected dict but got tensor. Initializing safe shape.")
        x_users = torch.zeros((len(labels_df), 768))
        
    # Load edges (Filter valid users only, drop redundant duplicate edges naturally)
    print("Parsing edge properties...")
    edges_df = pd.read_csv(edge_path)
    edges_df.drop_duplicates(subset=['source_id', 'target_id'], inplace=True)
    
    valid_edges = edges_df[edges_df['source_id'].isin(user_id_to_idx) & edges_df['target_id'].isin(user_id_to_idx)]
    src_list = valid_edges['source_id'].map(user_id_to_idx).astype(int).tolist()
    tgt_list = valid_edges['target_id'].map(user_id_to_idx).astype(int).tolist()
    
    src_set = set(zip(src_list, tgt_list))
                
    # Parse Twibot-22 dynamic bounds recursively
    if os.path.exists(twibot22_edge_path):
        import json
        with open(twibot22_edge_path, 'r') as f:
            t22_edges = json.load(f)
            
        for uid, relations in t22_edges.items():
            for rel in relations:
                rel_type, other_uid = rel[0], rel[1]
                
                if rel_type == 'followers':
                    src, tgt = other_uid, uid
                else: 
                    src, tgt = uid, other_uid
                    
                if src in user_id_to_idx and tgt in user_id_to_idx:
                    edge_tuple = (user_id_to_idx[src], user_id_to_idx[tgt])
                    src_set.add(edge_tuple)
            
    src_indices = [e[0] for e in src_set]
    tgt_indices = [e[1] for e in src_set]
    edge_index = torch.tensor([src_indices, tgt_indices], dtype=torch.long)
    
    data = Data(x=x_users, edge_index=edge_index, y=y, 
                train_mask=train_mask, val_mask=val_mask, test_mask=test_mask)
                
    return data, user_id_to_idx
