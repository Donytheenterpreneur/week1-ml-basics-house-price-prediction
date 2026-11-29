# Deep Learning Week 1: Numerical Pattern Predictor

A complete beginner-level PyTorch project for the Skill Nexis Week 1 assignment, **Neural Network Foundations & PyTorch**.

The mini project learns a generated numerical relationship:

**y = 3x² + 2x + 5 + noise**

The model receives only x and learns to predict y from examples. This repository demonstrates tensor operations, an MLP, forward propagation, MSE loss, backpropagation, training/validation/testing splits, and a comparison of two learning rates.

## Project structure

- notebooks/Numerical_Pattern_Predictor.ipynb: explained, executable assignment notebook
- src/pattern_predictor.py: dataset, model, training, evaluation, and graph-generation code
- src/train.py: command-line runner
- outputs/: generated actual-vs-predicted graph, loss curves, learning-rate comparison, and metrics
- assignment_notes.md: written assignment explanations and conclusion
- requirements.txt: Python dependencies

## Setup

Use Python 3.10 or newer.

Windows:
~~~bash
py -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
~~~

macOS/Linux:
~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
~~~

## Run from this folder

~~~bash
python -m src.train
~~~

Optional settings:
~~~bash
python -m src.train --epochs 350 --seed 42 --output-dir outputs
~~~

The command trains two models (learning rates 0.01 and 0.001), evaluates them on the same held-out test set, and regenerates the SVG graphs and metrics.json.

## Open the notebook

~~~bash
jupyter notebook
~~~

Open notebooks/Numerical_Pattern_Predictor.ipynb and run all cells from top to bottom. The notebook includes short theory notes, tensor practice, data generation, model training, learning-rate comparison, visualizations, and predictions for new inputs.

## Experiment settings

- 1,200 synthetic examples, with x generated between -3 and 3
- 70% training (840), 15% validation (180), 15% test (180)
- Network: 1 → 64 → 64 → 1, with ReLU hidden layers
- Loss: Mean Squared Error; optimizer: Adam
- Batch size: 32; epochs: 350 per experiment
- Learning rates: 0.01 and 0.001; seed: 42
- Target scaling is calculated from training data only

## Results from the included run

| Learning rate | Test MSE | Test RMSE | Test MAE | Test R² |
|---:|---:|---:|---:|---:|
| 0.01 | 0.06849 | 0.26170 | 0.20709 | 0.99915 |
| 0.001 | 0.03079 | 0.17546 | 0.13722 | 0.99962 |

For this deterministic run, 0.001 achieved lower test error. This is an observation for this model, data split, and training budget, not a universal rule that smaller learning rates always perform better.

## Assignment checklist

- [x] Explain neurons, weights, biases, epochs, batches, and learning rate
- [x] Create, reshape, multiply, and index tensors
- [x] Train a neural network on synthetic regression data
- [x] Plot training and validation loss
- [x] Compare two learning rates
- [x] Evaluate on a separate test split
- [x] Include actual-versus-predicted graph and results explanation

See assignment_notes.md for the written answers and conclusion. Run the notebook or script to generate all graph files in outputs/.
