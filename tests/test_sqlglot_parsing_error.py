import sys
from pathlib import Path

#print(str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "app/classifier"))
from static_features import compute_static_features_for_query
q = "call regexp_substring  (  repeat  (  left  (  crypt_key  (  char  (  65  )  ||char  (  69  )  ||char"  
feats = compute_static_features_for_query(q, rare_tokens=set())
print(feats["f_function_count"], feats["f_risky_function_count"])