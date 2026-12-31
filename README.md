# Repair-Prune test redundancy reduction: code and results

Top level: generator (datagen.py), methods (algorithms.py, fastops.py), loaders, run and analysis scripts, results/.
additional/: tuned and repair-only baselines, penalty weights, MAX-MIN ant system and 10,000-evaluation runs added in revision.
  extra.py is run as:  python additional/extra.py <code dir> <additional dir>   (needs both on the import path)

Not included: the T-MIS file (Test_Project_MIS.csv, download from Kaggle) and the OR-Library instances.
Requires Python 3.13, numpy, scipy, numba, pandas, statsmodels, matplotlib.
