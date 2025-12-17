import json
import numpy as np
import pandas as pd

class RobustEncoder(json.JSONEncoder):
    def default(self, obj):
        # 1. Handle actual Type Objects (e.g., np.dtype('int64'), pd.Int64Dtype)
        if isinstance(obj, np.dtype):
            return str(obj)  # returns "int64"
        elif isinstance(obj, pd.api.extensions.ExtensionDtype):
            return str(obj)  # returns "Int64" (for pandas nullable ints)

        # 2. Handle Numpy Numbers (e.g. 5, 10.2)
        elif isinstance(obj, (np.integer, np.int64)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64)):
            return float(obj)
        
        # 3. Handle Arrays
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
            
        # 4. Handle Pandas NA / NaT
        elif pd.isna(obj):
            return None
            
        return super().default(obj)
