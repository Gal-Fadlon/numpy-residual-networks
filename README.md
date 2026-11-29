# Residual networks in NumPy

A classifier built from matrix operations makes every gradient inspectable. Dense and residual blocks cache their activations for a handwritten backward pass. A separate finite-difference experiment compares the analytical gradients of a small dense network with perturbations of each weight and bias.

![Full-data Gaussian mixture training experiment](assets/gaussian-mixture-training.png)

## How much data reaches the optimizer?

On the five-class Gaussian mixture benchmark, using the first 200 training columns changed the result dramatically. The model architecture, held-out split and epoch budget stayed fixed. Training uses batches of 30 and discards the incomplete batch. The smaller run therefore also performs fewer parameter updates per epoch.

| Training input | Original held-out accuracy | Packaged runner, seed 42 |
| --- | ---: | ---: |
| Full split | 97.14% | 97.28% |
| First 200 columns | 19.94% | 19.94% |

The rerun uses per-unit bias gradients and consistent bias dimensions in the softmax head. The original training trace is shown above. The numerical gradient check is an independent check of a dense network, with a central difference step of 0.00001.

## Architecture

Three residual blocks connect through two dense ReLU layers and a softmax classifier. Each block adds its input to a learned two-matrix transformation. Features are columns in the included MATLAB arrays. NumPy handles training and SciPy reads the data.

## Getting started

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/check_gradients.py
python src/train.py --dataset GMMData
python src/train.py --dataset GMMData --limited
```

The same runner accepts PeaksData and SwissRollData. Use the epochs flag to shorten an experiment.
