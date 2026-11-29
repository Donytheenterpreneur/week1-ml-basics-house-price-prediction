# Week 1 Assignment: Neural Network Foundations & PyTorch

## Assignment 1: Understanding and Training a Neural Network

### 1. Core concepts

- **Neuron:** a computational unit that receives inputs, forms a weighted sum, adds a bias, and applies an activation function.
- **Weight:** a learnable value that controls how strongly an input contributes to a neuron's output.
- **Bias:** a learnable offset added to the weighted sum. It lets the neuron shift its activation.
- **Epoch:** one complete pass through all examples in the training dataset.
- **Batch:** a smaller group of examples processed together before an optimizer update. This project uses 32 examples per batch.
- **Learning rate:** controls the size of optimizer updates. A rate that is too high can make training unstable; a rate that is too low can make learning slower.

A neuron can be expressed as **activation(weighted sum + bias)**. For a layer, this is often written as **a = activation(Wx + b)**.

### 2. PyTorch tensor operations

The notebook demonstrates tensor creation with tensor(), zeros(), ones(), and arange(); shape inspection with shape and ndim; reshaping with reshape(); element-wise multiplication with *; matrix multiplication with @; and indexing such as tensor[0], tensor[1, 2], and tensor[:, 1].

A tensor is a multi-dimensional array. PyTorch uses tensors for data, model parameters, predictions, and gradients.

### 3. Synthetic regression data

The target is generated from:

**y = 3x² + 2x + 5 + noise**

The input x is generated between -3 and 3. The network receives x only and learns to predict y. The formula is used to generate sample targets; it is not supplied to the model as a feature.

There are 1,200 samples:
- Training: 70% = 840 samples
- Validation: 15% = 180 samples
- Testing: 15% = 180 samples

Training data updates the parameters. Validation data measures performance during training without updates. Test data is kept aside until final evaluation.

Target normalization uses only the training-set mean and standard deviation to avoid leakage from validation or test data.

### 4. Network and training process

Architecture: **1 input → 64 hidden units → 64 hidden units → 1 output**. The hidden layers use ReLU. The output layer is linear because this is a regression task.

- Loss function: Mean Squared Error (MSE)
- Optimizer: Adam
- Batch size: 32
- Epochs: 350 for each experiment
- Learning rates: 0.01 and 0.001

Training steps:
1. Forward propagation calculates predictions.
2. MSE compares predictions with target values.
3. loss.backward() calculates gradients (backpropagation).
4. optimizer.step() updates weights and biases.
5. Validation loss is calculated after each epoch without parameter updates.

### 5. Learning-rate comparison

| Learning rate | Test MSE | Test RMSE | Test MAE | Test R² |
|---:|---:|---:|---:|---:|
| 0.01 | 0.06849 | 0.26170 | 0.20709 | 0.99915 |
| 0.001 | 0.03079 | 0.17546 | 0.13722 | 0.99962 |

**Observation:** In this run, learning rate 0.001 produced lower validation loss and lower test error than 0.01. Both models learned the generated relationship. This result applies to this model, data split, seed, and training budget; it does not mean a smaller learning rate is always better.

R² is close to 1, meaning the model explains most of the variation in the held-out test targets. Error is not zero because the generated targets contain noise and the network approximates the relationship.

## Mini Project 1: Numerical Pattern Predictor

**Objective:** learn a numerical relationship from generated data and predict outputs for inputs not used for training.

**Method:** generate synthetic data; split into train, validation, and test sets; train a PyTorch MLP; compare two learning rates; evaluate on held-out test data; plot actual versus predicted values and loss curves.

**Required deliverables:**
- notebooks/Numerical_Pattern_Predictor.ipynb
- outputs/actual_vs_predicted.svg
- outputs/loss_curve.svg
- outputs/learning_rate_comparison.svg
- outputs/metrics.json

**Conclusion:** The neural network learned the quadratic relationship from examples without receiving the equation as an input feature. Its predictions followed the held-out test targets closely. The learning-rate experiment showed that optimizer settings affect convergence and test performance. In this run, 0.001 was the stronger of the two tested rates.
