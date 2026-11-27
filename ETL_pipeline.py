# Compatibility wrapper delegating to 1_etl.py
import importlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_mod = importlib.import_module('1_etl')
run_etl = _mod.run_etl
BASE_DIR = _mod.BASE_DIR
DB_PATH = _mod.DB_PATH

if __name__ == '__main__':
    run_etl()
