# Hybrid GCN-TabNet on the OASIS longitudinal dataset

Code and fold-level results for "A Hybrid Graph Neural Network and TabNet Framework for Dementia Prediction from Clinical Tabular Data".

## Data
Not included. Get the OASIS-2 longitudinal demographics table from https://sites.wustl.edu/oasisbrains/ and save it as `oasis_longitudinal.csv` with the columns
`Subject ID, MRI ID, Group, Visit, MR Delay, M/F, Hand, Age, EDUC, SES, MMSE, CDR, eTIV, nWBV, ASF`.
The analysis was run on the copy in the R package neurodatasets (`OASIS_long_tbl_df`, https://github.com/lightbluetitan/neurodatasets).

## Run
    pip install -r requirements.txt
    python gnn_tabnet_oasis.py oasis_longitudinal.csv results
    python summarise.py results
    python make_figures.py oasis_longitudinal.csv results figures

Jobs can be run one at a time by adding their names: `main`, `leak_visit`, `leak_cdr`, `leak_both`, `impute`, `graph`, `fair`, `screen`.
About 15 minutes in total on two CPU cores.

## Files in results
- `main_*`: Table 3 (upper part), Figs. 6-8; `fair_folds.csv`: Table 3 (lower part)
- `leak_*`: Table 4; `graph_*`: Table 5; `impute_*`: imputation analysis; `screen.csv`: validation-loss screening
- `permutation.csv`: Fig. 8b; `summary.txt`: printed tables and tests
