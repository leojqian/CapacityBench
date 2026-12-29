import json, sys, math, numpy as np
sys.path.insert(0, '.')
from modal_profiling import inrun_rebuild as IR
import pickle
doc = json.load(open('data/measured/bge-reranker-v2-m3.json'))
rows, phases = IR.collect(doc)
pickle.dump((rows, phases), open('rows.pkl','wb'))
print(len(rows))
