# Compatibility wrapper delegating to 3_forecast_model.py
import importlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_mod = importlib.import_module('3_forecast_model')
train_and_forecast = _mod.train_and_forecast
BASE_DIR = _mod.BASE_DIR
DB_PATH = _mod.DB_PATH

if __name__ == '__main__':
    train_and_forecast()
