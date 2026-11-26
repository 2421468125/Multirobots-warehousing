"""Compatibility entry point for the training job started before directory reorganization."""
import runpy
import sys
from pathlib import Path

if __name__ == '__main__':
    directory = Path(__file__).resolve().parent / 'training'
    sys.path.insert(0, str(directory))
    runpy.run_path(str(directory / 'paper_select.py'), run_name='__main__')
