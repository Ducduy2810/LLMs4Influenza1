# LLMs4Influenza1
This repository contains the GPT-2 notebook and Python code for weekly influenza-like illness (ILI) forecasting experiments using HorizonBlend.

## Method overview

HorizonBlend combines two forecasting branches: a direct branch that predicts the original target series, and a seasonal-difference branch whose forecasts are causally reconstructed to the original scale. For each dataset, three mixing weights are calibrated for forecast weeks 1–4, 5–8, and 9–13. The weights are learned from rolling out-of-fold (OOF) forecasts inside the training split and are frozen before evaluation on the test set.

## Repository contents

- `Kaggle_Horizon_Blend_All_5_Datasets_Seeds_2021_2024_2022.ipynb` — Kaggle notebook for five datasets and three seeds.
- `flu_horizon_5datasets_csv.zip` — the five CSV datasets used by the experiment.
- `experiment.py` — experiment orchestration, training, forecasting, and evaluation.
- `common.py`, `direct_core.py` — shared data utilities, model, and training code.
- `report_base.py`, `horizon_report.py` — metric summaries, learned weights, and result tables.

## Run the notebook on Kaggle

1. Download the `.ipynb` file from this repository and import it into Kaggle.
2. Enable GPU and Internet in the notebook settings. Internet access is needed to download GPT-2 if it is not already cached.
3. Run all cells.
4. Results are written under `/kaggle/working/flu_horizon_...`; download the output folder after the run completes.

The notebook embeds the five CSV files and the Python source modules, so no separate Kaggle Input dataset is required. It first runs a small smoke test to check the pipeline; smoke-test metrics are not experimental results.

## Experiment configuration

- Backbone: `openai-community/gpt2`, configured with 6 transformer blocks.
- Input context: 52 weeks; forecast horizon: 13 weeks.
- Datasets: Flu North China, Flu South China, Flu USA, ILI North China, and ILI South China.
- Seeds: `2021`, `2024`, and `2022`.
- Maximum epochs: 64; early-stopping patience: 10; batch size: 16; learning rate: `1e-4`.
- Rolling OOF folds: 3; horizon groups: weeks 1–4, 5–8, and 9–13.
- Metrics: MAE, MSE, Pearson correlation, and Spearman correlation.

The reported Kaggle environment used Python 3.13, PyTorch 2.11.0+cu130, Transformers 5.20.2, Tokenizers 0.23.3, NumPy 2.1.3, pandas 2.3.3, SciPy 1.16.3, and Matplotlib 3.10.0. The notebook only adjusts Transformers and Tokenizers when needed; keep the Kaggle-provided PyTorch/CUDA installation to preserve GPU compatibility.

## Run the Python scripts outside the notebook

Extract `flu_horizon_5datasets_csv.zip` into a `dataset/` directory. From the directory containing the `.py` files, run:

```bash
python -u experiment.py \
  --data-dir ./dataset \
  --output ./outputs/horizon_blend \
  --targets Flu_in_NorthChina,Flu_in_SouthChina,Flu_in_USA,ILI_in_NorthChina,ILI_in_SouthChina \
  --seeds 2021,2024,2022 \
  --backbone openai-community/gpt2 \
  --layers 6 --epochs 64 --patience 10 \
  --batch-size 16 --lr 0.0001 \
  --folds 3 --outer-size 39 --inner-size 26 \
  --weight-shrinkage 0.01
```

Install compatible dependencies and use a CUDA-capable GPU for practical runtimes. Keep the Python modules together so their imports resolve.

## Main output files

The experiment writes files including `four_metrics_table.csv`, `summary.csv`, `all_runs.csv`, `horizon_weights.csv`, `horizon_blend_comparison.csv`, and `paired_intervals.csv`.

## Baseline note

`baseline` is the seasonal-difference reference arm implemented in this experimental pipeline. It should only be described as an exact reproduction of the original paper's baseline if its full configuration, data split, and evaluation protocol have been independently matched to that paper.
