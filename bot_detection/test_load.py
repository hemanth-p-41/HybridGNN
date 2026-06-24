import sys
import torch
import pandas as pd
import pandas.core.indexes.base as base_index
import types

# Create a mock module for pandas.core.indexes.numeric
mock_numeric = types.ModuleType('pandas.core.indexes.numeric')
mock_numeric.Int64Index = base_index.Index
mock_numeric.NumericIndex = base_index.Index
sys.modules['pandas.core.indexes.numeric'] = mock_numeric

# Patch BlockPlacement
import pandas.core.internals.blocks as blk
orig_nb = blk.new_block
def patched_nb(values, placement, ndim=None, refs=None):
    from pandas._libs.internals import BlockPlacement
    if isinstance(placement, slice):
        placement = BlockPlacement(placement)
    return orig_nb(values, placement=placement, ndim=ndim, refs=refs)
blk.new_block = patched_nb

res = torch.load('../Twibot-20/user_info.pt', map_location='cpu', weights_only=False)
print("Keys:", res.keys())
for k, v in res.items():
    if hasattr(v, 'shape'):
        print(f"Key '{k}' shape:", v.shape)
    else:
        print(f"Key '{k}' type:", type(v))
