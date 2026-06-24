import sys; import torch; import json; import pandas as pd; import types; import pandas.core.indexes.base as base_index
mock_numeric = types.ModuleType('pandas.core.indexes.numeric'); mock_numeric.Int64Index = base_index.Index; mock_numeric.NumericIndex = base_index.Index; sys.modules['pandas.core.indexes.numeric'] = mock_numeric
import pandas.core.internals.blocks as blk
orig_nb = blk.new_block
def patched_nb(values, placement, ndim=None, refs=None):
    from pandas._libs.internals import BlockPlacement
    if isinstance(placement, slice): placement = BlockPlacement(placement)
    return orig_nb(values, placement=placement, ndim=ndim, refs=refs)
blk.new_block = patched_nb

res = torch.load('../Twibot-20/user_info.pt', map_location='cpu', weights_only=False)
uid_map_20 = res['uid_to_user_index']

with open('../data/Twibot-22/label_new.json', 'r') as f:
    label_22 = json.load(f)

overlap = sum(1 for uid in label_22 if uid in uid_map_20)
print(f"Twibot-22 labels: {len(label_22)}")
print(f"Overlap with Twibot-20 user_info.pt: {overlap}")
