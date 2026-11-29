# Training and checking residual networks in NumPy

Build a multiclass classifier from matrix operations, including the backward pass. The task has two separate tests of success. A derivative should predict how the loss changes under a small weight perturbation. A model using those derivatives should learn a useful decision boundary on held-out points. The datasets range from two-dimensional Swiss Roll and Peaks to a five-dimensional Gaussian mixture.

![A residual block unfolded into its learned and identity paths, with the full GMM classifier and the backward sum](assets/architecture.svg)

## Where the gradients come from

Each input column is a sample. In a residual block the first affine map expands it to 30 features, ReLU gates those features and the second matrix projects them back to the input dimension. Adding the original column gives **y = x + W₂ ReLU(W₁x + b)**. In backpropagation the incoming derivative travels straight through the addition as well as through the learned path. Their sum is the derivative passed to the preceding layer.

The GMM runner interleaves three such blocks with dense transformations from 5 features to 6 and back to 5, then computes five class probabilities with softmax. Minibatch momentum updates use learning rate 0.1, momentum 0.9 and batches of 30. The layer implementations retain the inputs they need for their vector–Jacobian products. [Layer implementation](src/nn.py) · [Training configuration](src/train.py)

## Checking the derivatives

The original numerical investigation tested softmax, individual layer Jacobians and the assembled network before comparing training curves. The standalone [gradient check](src/check_gradients.py) exercises a specific 2 → 4 → 3 dense ReLU network on five synthetic samples. It perturbs each weight and bias by ±10⁻⁵, then compares the central-difference gradient with the analytical one. The relative norm difference in a repeat run was **1.84 × 10⁻⁹**. This is a check of the dense example. Residual classifier performance is measured separately below.

## How much data reaches the optimizer?

| GMM training columns | Original held-out accuracy | Packaged model, seed 42 |
| --- | ---: | ---: |
| Full split | 97.14% | 97.28% |
| First 200 | 19.94% | 19.94% |

Both packaged runs use 500 epochs and the same validation arrays. The limited setting takes the **first** 200 columns and drops the incomplete last batch, leaving six updates per epoch. The comparison therefore changes both the available examples and the total number of optimizer steps. Its 19.94% result is close to the 20% uniform-guess reference for five classes.

![Historical training and held-out accuracy for the full Gaussian mixture experiment](assets/gaussian-mixture-training.png)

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
