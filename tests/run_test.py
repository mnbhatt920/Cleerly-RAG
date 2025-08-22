import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from rag_engine import build_or_load_index
test_dir = "data/test"

build_or_load_index(test_dir, force_rebuild=True)

