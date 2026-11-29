"""Fit a residual classifier to one of the included benchmark splits."""

import argparse
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from nn import Layer, LossLayer, NeuralNetwork, ResidualLayer, activations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['GMMData', 'SwissRollData', 'PeaksData'], default='GMMData')
    parser.add_argument('--epochs', type=int, default=500)
    parser.add_argument('--limited', action='store_true', help='Use the first 200 training columns.')
    args = parser.parse_args()
    np.random.seed(42)
    data = loadmat(Path(__file__).resolve().parents[1] / 'data' / (args.dataset + '.mat'))
    x, y = data['Yt'], data['Ct']
    if args.limited:
        x, y = x[:, :200], y[:, :200]
    dim = x.shape[0]
    relu = activations['relu']
    network = NeuralNetwork([
        ResidualLayer(dim, 30, relu), Layer(dim, 6, relu),
        ResidualLayer(6, 30, relu), Layer(6, dim, relu),
        ResidualLayer(dim, 30, relu), LossLayer(dim, y.shape[0]),
    ])
    network.train(x, y, mb_size=30, alpha=0.1, beta=0.9, num_iterations=args.epochs)
    predictions = network.predict_probs(data['Yv']).argmax(axis=0)
    accuracy = np.mean(predictions == data['Cv'].argmax(axis=0))
    print(f'{args.dataset} | held-out accuracy {accuracy:.2%}')


if __name__ == '__main__':
    main()
