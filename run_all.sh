#!/bin/bash
source ~/fp_venv/bin/activate
cd /mnt/e/fp_code
C=/mnt/e/fp_code/data/CellData/chest_xray
O=/mnt/e/fp_code/data/CellData/OCT
python bp_baseline.py --task cxr --data_dir $C --reps 20 --size 64 --out bp_cxr_final.csv
python bp_baseline.py --task cxr --data_dir $C --reps 20 --size 64 --fixed_epochs 100 --lr 1e-3 --name "BP (fixed 100 ep)" --out bp_cxr_fixed.csv
python bp_baseline.py --task oct --data_dir $O --reps 20 --size 64 --out bp_oct_final.csv
python bp_baseline.py --task oct --data_dir $O --reps 20 --size 64 --fixed_epochs 100 --lr 1e-3 --name "BP (fixed 100 ep)" --out bp_oct_fixed.csv
python run_experiments.py --task cxr --data_dir $C --reps 20 --size 64 --out results_cxr_final.csv
python run_experiments.py --task oct --data_dir $O --reps 20 --size 64 --out results_oct_final.csv
python run_experiments.py --task fmnist --reps 10 --out results_fmnist_final.csv
python bp_baseline.py --task fmnist --reps 10 --out bp_fmnist_final.csv
echo ALL DONE
