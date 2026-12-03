"""Reproduce the Texas permit results and dashboard from the included CSV.

Input: data/raw/TXBPPRIV.csv. Outputs: data/clean, output, dashboard/panel.md and
docs/index.html. Uses the same Python interpreter as this launcher.
"""
from pathlib import Path
import subprocess
import sys

root=Path(__file__).resolve().parent
for name in ['analyze.py','exhibits.py','dashboard.py']:
    print('Running',name,flush=True)
    subprocess.run([sys.executable,str(root/'code'/name)],cwd=root,check=True)
print('Finished. Open output/accuracy.csv for the results and docs/index.html for the dashboard.')
