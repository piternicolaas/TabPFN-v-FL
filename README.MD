# TabPFN vs. Federated Learning

Experiment code for the WWW'27 paper *Federated Learning vs TabPFN: Does Data Federation Still Add Value for Rare Clinical Outcomes?*.

## Installation

1. Install [FLamby](https://github.com/owkin/FLamby#installation) by following its instructions. Ensure you install the Heart and TGCA-BRCA datasets in this process.
2. Install the additional requirements:

   ```bash
   pip install -r requirements.txt
   ```

## Usage

Experiments are run through `run_cv.py`, which wraps the cross-validation functions in `cv_core.py`:

```bash
python run_cv.py <dataset_index>
```

| Index | Dataset |
|-------|---------|
| 0     | Thyroid |
| 1     | Heart   |
| 2     | BRCA    |
| 3     | Pima    |

For example, to run the BRCA experiment:

```bash
python run_cv.py 2
```

Output is stored in `results_CV/<dataset_name>/predictions`

## Data Analysis

Analysis of predictions goes through `data_and_analysis/analysis.py`. This file generates the Latex tables for the manuscript and other results described in the text.

## Repository Structure

| File          | Description                                                        |
|---------------|--------------------------------------------------------------------|
| `cv_core.py`  | Functions for loading data and running the cross-validation experiments. Additional settings are configured here. |
| `run_cv.py`   | Command-line entry point that wraps `cv_core.py`.                  |
