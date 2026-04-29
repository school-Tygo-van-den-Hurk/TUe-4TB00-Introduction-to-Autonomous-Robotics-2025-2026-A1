[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/tXyQnuPJ)
# Deep Learning Assignment

## Introduction

In this assignment you will implement a neural network from scratch using NumPy. The assignment is split into three parts:

- Assignment 1 - the forward pass: activations, linear layers, and loss
- Assignment 2 - the backward pass: gradients, backpropagation, and RMSprop
- Assignment 3 - extending from regression to classification: softmax and cross entropy

Each function is implemented in a separate file in `src/`. The notebooks walk you through the theory and tell you which file to edit at each step. After implementing a function, you run the corresponding test to verify your implementation is correct.

## Setup
Just like in the introduction assignment: create a virtual environment, activate it, and install the requirements. In case you encounter any issues, please check the [troubleshooting page](https://github.com/TUe-4TB00/troubleshooting) that we have created.

## Project Structure

```
deep-learning-assignment/
├── src/                   # Your implementations go here
├── tests/                 # Do not modify these
├── assets/                # Pre-trained weights for the demo
├── assignment1.ipynb
├── assignment2.ipynb
├── assignment3.ipynb
├── README.md
└── requirements.txt

```

## Workflow

1. Open the assignment notebook (e.g., `assignment1.ipynb`) and read the explanation for a task
2. Edit the corresponding files in `src/` or edit the corresponding cell in the notebook
3. Run the test cell in the notebook to check your implementation
4. Move on to the next task

You can also run all tests at once from the terminal with `pytest`.

## Important Notes

- Implement everything using NumPy only. Do not import TensorFlow or any other deep learning library in your `src/` files.
- Run the notebooks from the project root directory, otherwise the imports from `src/` and the `!pytest` calls will not work. In VSCode, open the folder `deep-learning-assignment/` directly rather than a subfolder.
- Do not modify any files in `tests/`.