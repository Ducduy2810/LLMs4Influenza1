# LLMs4Influenza1
This repository contains the GPT-2 HorizonBlend experiment and model-specific Kaggle notebooks for GPT4TS, LLaMA 2, LLaMA 3, Gemma 2, and Time-LLM. The experiments forecast weekly influenza/ILI targets across five public datasets.

## Method

HorizonBlend combines two forecast branches: a direct branch for the original target series and a seasonal-difference branch that is causally reconstructed to the original scale. A direct-branch weight is learned separately for each dataset and each horizon group (weeks 1–4, 5–8, and 9–13). Calibration uses rolling out-of-fold forecasts from the training split only; the learned weights are frozen before test evaluation.

## Run on Kaggle

1. Open the model-specific `.ipynb` from this repository, download it, and import/upload it into Kaggle.
2. Enable a GPU and Internet access. The reported six-block experiments used a Tesla T4.
3. For LLaMA 2, LLaMA 3, and Gemma 2, first accept the model terms and obtain Hugging Face access. Add a Kaggle Secret named `HF_TOKEN` containing a read token; do not paste the token into a notebook cell.
4. Run all cells. The notebook writes the run folder and result tables under `/kaggle/working/`.

No separate Kaggle Input dataset is required by these notebooks because they embed the CSV data. `flu_horizon_5datasets_csv.zip` is also included in the repository for separate data access or script workflows.

## Common experiment settings

The GPT-2 result used Python 3.13, PyTorch 2.11.0+cu130, Transformers 5.20.2, and Tokenizers 0.23.3. The exact package environment may differ by model notebook; keep the Kaggle-provided PyTorch/CUDA build and follow the setup cell in the selected notebook.

## Files
- `dataset/5datasets_csv.zip` contains the five source CSV files.
- Each model folder (`ChatGPT2/`, `GPT4TS/`, `LLAMA2/`, `LLAMA3/`, `GEMMA2/`, `TIMELLM/`) contains its Kaggle notebook and Python modules.
- `experiment.py`, `common.py`, `direct_core.py`, `report_base.py`, and `horizon_report.py` are the GPT-2 pipeline modules at the repository root.
- The model-specific notebooks embed their corresponding source modules so each can be run independently in Kaggle.

## Baseline and result interpretation

`baseline` is the seasonal-difference reference arm in this experimental pipeline. It should only be described as an exact reproduction of the original paper baseline if the original settings, data splits, and evaluation protocol have been independently matched. The archived model results are the six-block experiments specified in the table above.
