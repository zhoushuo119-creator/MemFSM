#!/usr/bin/env python3
"""Mem0 × FreshQA only"""
from pathlib import Path as _Path
_REPO = str(_Path(__file__).resolve().parents[2])
import sys, os
os.chdir(f"{_REPO}")
sys.path.insert(0, f"{_REPO}/code/eval")
from run_mem0_validmem_freshqa import run_freshqa
run_freshqa()
