# AI 100 Midterm — Hockey Shot Goal Prediction (PyTorch MLP)

This repo satisfies the AI 100 midterm submission requirements:
- PDF report included in `reports/AI100_Midterm_Report.pdf`
- Runnable code included (PyTorch MLP + preprocessing + evaluation)
- Example data in `data/raw_data.csv` + optional synthetic expansion to ~1,014 samples

## Quickstart (Run Locally)

### 1) Install
```bash
python -m pip install -r requirements.txt
```

### 2) (Optional) Expand dataset to ~1,014 rows
```bash
python tools/generate_synthetic_data.py --input data/raw_data.csv --output data/synthetic_data.csv --n 1014 --seed 42
```

### 3) Train + Evaluate
Using the small starter dataset:
```bash
python main.py --data data/raw_data.csv
```

Or using the expanded dataset:
```bash
python main.py --data data/synthetic_data.csv
```

## Outputs
Run creates the following in `outputs/`:
- `loss_curve.png`
- `roc_curve.png`
- `confusion_matrix.png`
- `metrics.json`

## Repo Layout
- `src/` modular code (preprocess, model, train, evaluate)
- `tools/` synthetic dataset generator
- `data/` CSV datasets
- `reports/` PDF report + rubric

## Notes
- This is a binary classification task: goal (1) vs no goal (0)
- Model: multilayer perceptron (MLP) with BCE loss and Adam optimizer
