"""Fit an independently seeded MLP with train-only statistics and updates."""

import numpy as np

from .readout import MLPReadout, probabilities


def _initialize(features, hidden, rng):
    mean = features.mean(axis=0)
    std = features.std(axis=0)
    scale = np.where(std > 1e-12, std, 1.0)
    sizes = [features.shape[1], *hidden, 1]
    weights = [rng.standard_normal((width, next_width)) * np.sqrt(2.0 / width)
               for width, next_width in zip(sizes, sizes[1:])]
    biases = [np.zeros(width) for width in sizes[1:]]
    return MLPReadout(mean, scale, weights, biases)


def _gradients(head, inputs, targets):
    activations = head.layers(inputs)
    logits = activations[-1] @ head.weights[-1] + head.biases[-1]
    error = (probabilities(logits) - targets) / len(inputs)
    gradients = []
    for index in range(len(head.weights) - 1, -1, -1):
        gradients.append((activations[index].T @ error, error.sum(axis=0)))
        if index:
            error = (error @ head.weights[index].T) * (activations[index] > 0)
    return [gradient for pair in reversed(gradients) for gradient in pair]


def epochs(features, targets, settings, seed):
    """Yield the live model after each fixed Adam epoch."""
    rng = np.random.default_rng(seed)
    head = _initialize(features, settings["hidden"], rng)
    normalized = (features - head.mean) / head.scale
    parameters = [parameter for pair in zip(head.weights, head.biases) for parameter in pair]
    first_moments = [np.zeros_like(parameter) for parameter in parameters]
    second_moments = [np.zeros_like(parameter) for parameter in parameters]
    beta1, beta2, epsilon = 0.9, 0.999, 1e-8
    size = settings["batch_size"]
    step = 0
    for epoch in range(1, settings["epochs"] + 1):
        shuffled = rng.permutation(len(normalized))
        for start in range(0, len(shuffled), size):
            indices = shuffled[start:start + size]
            gradients = _gradients(head, normalized[indices], targets[indices])
            step += 1
            rate = settings["learning_rate"] * np.sqrt(1.0 - beta2 ** step) / (1.0 - beta1 ** step)
            for parameter, first, second, gradient in zip(parameters, first_moments, second_moments, gradients):
                first *= beta1
                first += (1.0 - beta1) * gradient
                second *= beta2
                second += (1.0 - beta2) * gradient ** 2
                parameter -= rate * first / (np.sqrt(second) + epsilon * np.sqrt(1.0 - beta2 ** step))
        yield epoch, head
