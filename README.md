# FairMobi-Net

Code for the paper *Generating equitable urban human flows with a fairness-aware deep learning model* (Cities, 2025).

Paper: https://doi.org/10.1016/j.cities.2025.106296

Models that predict how many people travel between two neighborhoods tend to be least accurate for low-income areas, and plans built on those predictions inherit the bias. FairMobi-Net predicts census-tract to census-tract flows with a fairness term in its loss, so the error is spread more evenly across income groups. It is tested in four U.S. areas: Atlanta MSA, Harris County, King County and Suffolk County.

## How it works

- **Inputs.** For each origin and destination tract: points of interest, land use and street network from OpenStreetMap, population and per-capita income from the Census, and the distance between them. Observed flows come from Spectus (formerly Cuebiq) mobility data for February 2020.
- **Model.** A classifier predicts whether a flow exists and a regressor predicts its size. The output is their product.
- **Fairness.** Tract pairs are grouped by their income difference. The loss adds a demographic parity term on the prediction errors of these groups, scaled by a coefficient ζ between 0 and 1. The best ζ is picked per area.
- **Baselines.** Deep Gravity (DG), GMEL, a regression transformer (RT) and the radiation model (RM).

Accuracy (NRMSE) and fairness (PDP) as ζ changes, in the four areas:

![Accuracy and fairness against the fairness coefficient](figures/zeta_tradeoff.png)

Error ratio by income group for FairMobi-Net and the baselines:

![Error ratio by income group](figures/group_error.png)

## Files

| File | Purpose |
|---|---|
| `preprocessing.py`, `nbks/county_data_maker.ipynb` | Build the tract features and the flow table for one area |
| `main.py`, `config/train.yaml` | Train and test a model for one area and one ζ |
| `models/fairmb.py` | FairMobi-Net, in regression and binary versions |
| `train.py`, `test.py` | Training loop with the fairness loss, and evaluation |
| `utils/fairness.py`, `utils/metrics.py` | Fairness term, PDP and accuracy metrics |
| `utils/adjacency_matrix.py` | Tract adjacency |
| `log/` | Logging |

## Usage

```bash
python main.py --model fairmb --coef 0.3 --place Atlanta --device cuda --lr 0.0001 --batch-size 256 --epochs 500 --op reg
```

`--coef` is ζ. Run it from 0.1 to 1.0 in steps of 0.1 to reproduce the sweep. `--op` is `reg` or `binary`. Inputs are read from `data/processed/{place}_feat.parquet`.

Baseline implementations: [DG](https://github.com/scikit-mobility/DeepGravity), [GMEL](https://github.com/jackmiemie/GMEL), [RT](https://github.com/jadore801120/attention-is-all-you-need-pytorch), [RM](https://github.com/scikit-mobility/scikit-mobility/blob/master/skmob/models/radiation.py).

## Data

This repository holds code only. The flow data are licensed from Spectus and cannot be redistributed, so no data, trained model or output is included.

## Citation

Liu, Z., Huang, L., Fan, C., & Mostafavi, A. (2025). Generating equitable urban human flows with a fairness-aware deep learning model. *Cities*, 167, 106296. https://doi.org/10.1016/j.cities.2025.106296

## License

The code is released under the MIT License. See `LICENSE`.
