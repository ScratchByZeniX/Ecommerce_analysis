# Compatibility wrapper delegating to 2_recommend_model.py
import importlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_mod = importlib.import_module('2_recommend_model')
build_recommendations = _mod.build_recommendations
BASE_DIR = _mod.BASE_DIR
DB_PATH = _mod.DB_PATH

if __name__ == '__main__':
    build_recommendations()
