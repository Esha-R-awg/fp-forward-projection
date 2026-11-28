# Forward Projection (FP) + Stream-Ridge / Joint-FP / Ensemble -- experiment package

## Datasets
| Role | Dataset | Link |
|---|---|---|
| Paper (few-shot, primary) | Paediatric chest X-ray (CXR, 3-class) and OCT (CNV vs normal), Kermany et al., Cell 2018 | https://data.mendeley.com/datasets/rscbjbr9sj/3  (**verify link**; cited as ref. 31 in the paper) |
| Paper (pre-processed splits, exact replication) | `fp_datasets` (all datasets, folds) | https://data.mendeley.com/datasets/fb7xddyxs4/2  (from the paper's Data availability) |
| Paper's own code | Original FP implementation | https://github.com/robertoshea/forward_projection (DOI 10.5281/zenodo.17958941) |
| Benchmark (full data) | Fashion-MNIST, MLP 3x1000 | https://github.com/zalandoresearch/fashion-mnist (auto-downloaded via scikit-learn / OpenML) |
| Other paper datasets (optional) | PTB-XL (MI vs normal), Human non-TATA Promoters, CIFAR-10 | https://physionet.org/content/ptb-xl/ , GenomicBenchmarks, https://www.cs.toronto.edu/~kriz/cifar.html |

Expected folders: `chest_xray/{train,test}/{NORMAL,PNEUMONIA}` and `OCT2017/{train,test}/{NORMAL,CNV,...}`.
The paper's CXR test counts (234 / 242 / 148) match the Kermany `test` folder. The paper's OCT test counts (149 / 178) do **not**
match the Kermany OCT `test` folder (250 per class), so for OCT use the Mendeley `fp_datasets` split or state the difference.

## Run order
```bash
pip install numpy scipy scikit-learn pandas matplotlib pillow      # torch only for bp_baseline.py
python run_experiments.py --task synthetic --reps 3                 # smoke test (tested)
python run_experiments.py --task fmnist --reps 5                    # benchmark
python run_experiments.py --task cxr --data_dir <path> --reps 20    # few-shot (use --size 64 if slow)
python run_experiments.py --task oct --data_dir <path> --reps 20
python bp_baseline.py --task cxr --data_dir <path> --reps 20 --out bp_cxr.csv     # backprop reference
python make_figures.py results_cxr.csv bp_cxr.csv results_oct.csv bp_oct.csv results_fmnist.csv bp_fmnist.csv --outdir figs
```

## Variants (ablation, as in the compendium's validation protocol V2)
RF -> FP (base) -> +Stream-Ridge -> +Joint -> +Joint+Stream-Ridge -> +Ensemble (E=5).
Which variant is "best" is decided by these runs, not assumed.

## Known limits (state them in the paper)
* Re-implementation from the main text; the paper's Supplementary S.3 convolution details were not available -> numbers may differ from the paper.
* `--pos_frac 0.25` subsamples conv positions in the Gram accumulation (Fast-Solve part 3). Use 1.0 for an exact solve.
* `bp_baseline.py` was not executed where it was authored (no PyTorch); run its `--task synthetic` first.
* Tested here only on synthetic data. No real-dataset result exists yet.
