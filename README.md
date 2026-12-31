# Repair-Prune test redundancy reduction: code and results

Top level: generator (datagen.py), methods (algorithms.py, fastops.py), loaders,
run and analysis scripts, results/.
additional/: tuned and repair-only baselines, penalty weights, MAX-MIN ant system
and 10,000-evaluation runs added in revision. Run extra.py as:

```
python additional/extra.py <code dir> <additional dir>
```

(it needs both folders on the import path)

## Datasets (not included)

- **T-MIS**: download `Test_Project_MIS.csv` from [Kaggle](https://www.kaggle.com/datasets/zumarkhalid/testcase-data-set-of-an-mis-system-with-priority) and put it in a folder named `tmis_raw`.
- **OR-Library set covering** (70 instances): download the `scp*.txt` files from [OR-Library](https://people.brunel.ac.uk/~mastjjb/jeb/orlib/scpinfo.html) and put them in a folder named `orlib`.
 
## Requirements
 
Python 3.13, numpy, scipy, numba, pandas, statsmodels, matplotlib.
