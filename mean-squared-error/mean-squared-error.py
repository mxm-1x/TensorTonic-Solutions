import numpy as np

def mean_squared_error(y_pred, y_true):
    total = 0.0
    for prediction, target in zip(y_pred, y_true):
        difference = prediction - target
        total += difference * difference
    return total / len(y_pred)
