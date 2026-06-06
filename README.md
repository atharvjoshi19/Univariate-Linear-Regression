# Univariate Linear Regression from Scratch using Gradient Descent

A simple implementation of **Univariate Linear Regression** built completely from scratch using Python and NumPy. This project demonstrates how gradient descent works internally without relying on machine learning libraries such as Scikit-Learn.

The program:

* Computes the cost function manually
* Computes gradients manually
* Optimizes parameters using gradient descent
* Visualizes the training process using multiple plots.
* Predicts outputs for new inputs

---

## Features

* Linear Regression from scratch
* Gradient Descent optimization
* Cost vs Iterations visualization
* Regression line visualization
* 3D Gradient Descent trajectory visualization
* User-defined dataset and learning rate
* Prediction on unseen data

---

## Mathematical Background

The hypothesis function is:

$$
\hat{y}=wx+b
$$

The cost function is:

$$
J(w,b)=\frac{1}{2m}\sum_{i=1}^{m}(wx^{(i)}+b-y^{(i)})^2
$$

Gradient descent updates the parameters according to:

$$
w = w - \alpha \frac{\partial J}{\partial w}
$$

$$
b = b - \alpha \frac{\partial J}{\partial b}
$$

where $\alpha$ is the learning rate.

---

## Example

### Input

Enter the feature of your choice
Size

Enter the label of your choice
Price

Enter values for feature Size
1 2 3 4 5

Enter the values for label Price
2 4 6 8 10

Enter learning rate
0.01

### Output

Converged after XXXX iterations

w = 2.0
b = 0.0

---

## Visualizations

### 1. Training Dataset

Displays the original data points.

### 2. Regression Line

Compares the learned model with the training data.

### 3. Cost vs Iterations

Shows how the cost decreases as gradient descent progresses.

### 4. Gradient Descent Trajectory (3D)

Visualizes the path taken by gradient descent through the parameter space (`w`, `b`, and cost).

---

## Project Structure

```text
.
├── Univariate Linear Regression from scratch.py
└── README.md
```

---

## Learning Objectives

This project was built to understand:

* How linear regression works internally
* How gradients are derived and used
* How gradient descent converges
* How model parameters affect the cost function

---
