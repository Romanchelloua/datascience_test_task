# Task 1: MNIST Classification with OOP

## Project Overview
This project implements a digit recognition system using three different machine learning architectures: **Random Forest**, **Feed-Forward Neural Network**, and **Convolutional Neural Network**. The core focus is on **Object-Oriented Programming (OOP)** to ensure a clean, swappable interface for all models.

## Architecture
* **MnistClassifierInterface**: An abstract base class defining the required `train` and `predict` methods.
* **Model Implementations**: Three specific classes (`RandomForestModel`, `FFNNModel`, `CNNModel`) that inherit from the interface.
* **MnistClassifier Wrapper**: A manager class that takes an algorithm name ('rf', 'nn', or 'cnn') as input and provides a consistent prediction structure regardless of the selected model.

## Setup & Usage
1. **Install Dependencies**: `pip install -r requirements.txt`
2. **Demo**: Open `task1_demo.ipynb` to see the training process and performance comparison of all three models.