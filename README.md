# Training and checking residual networks in NumPy

## The problem

Build a multiclass classifier from matrix operations, including the backward pass. The task has two separate tests of success. A derivative should predict how the loss changes under a small weight perturbation. A model using those derivatives should learn a useful decision boundary on held-out points. The datasets range from two-dimensional Swiss Roll and Peaks to a five-dimensional Gaussian mixture.

The input to the Gaussian mixture task is a five-number feature vector. The output is one of five labels. The supplied arrays put samples in columns and store each label as a one-hot column. A classifier therefore has to preserve the sample axis through every matrix multiply and turn the final score vector for each column into a probability distribution. A transpose error can produce arrays that broadcast successfully while updating the wrong weights.

There are three levels to the investigation. First establish the relationship between a scalar loss and its derivatives. Then assemble layers that can pass loss derivatives backward without explicitly constructing a large Jacobian. Finally train on the supplied splits and check what changes when the available training columns are restricted. A small finite-difference discrepancy and high held-out accuracy answer different parts of this problem.

## Residual classifier architecture

![A residual block unfolded into its learned and identity paths, with the full GMM classifier and the backward sum](assets/architecture.svg)

## Where the gradients come from

Each input column is a sample. In a residual block the first affine map expands it to 30 features, ReLU gates those features and the second matrix projects them back to the input dimension. Adding the original column gives **y = x + W₂ ReLU(W₁x + b)**. In backpropagation the incoming derivative travels straight through the addition as well as through the learned path. Their sum is the derivative passed to the preceding layer.

The GMM runner interleaves three such blocks with dense transformations from 5 features to 6 and back to 5, then computes five class probabilities with softmax. The runner uses batches of 30 and learning rate 0.1. The layers maintain moving averages with coefficient 0.9, but the actual parameter updates subtract the current minibatch gradients. The effective optimizer is minibatch SGD. The layer implementations retain the inputs they need for their vector–Jacobian products. [Layer implementation](src/nn.py) · [Training configuration](src/train.py)

### Following one GMM minibatch

| Boundary in the forward pass | Shape with 30 samples | What must be preserved |
| --- | --- | --- |
| Input and first residual output | 5 × 30 | The residual transform returns five values so it can be added to the input. |
| First dense map and middle residual output | 6 × 30 | Each column stays attached to the same target after the width change. |
| Second dense map and final residual output | 5 × 30 | The last block operates in the original feature dimension. |
| Output probabilities | Five classes for each of 30 columns | The largest probability supplies the predicted label for that sample. |

Forward evaluation caches the pre-activation where ReLU will need its derivative. During the reverse pass a block uses the incoming loss derivative to calculate gradients for its two matrices and bias as well as the derivative with respect to its input. Summing bias contributions over samples gives one update per unit. Once the backward pass reaches the first block, a parameter update can be applied to all layers using gradients evaluated at the same weights.

This ordering explains why a skip connection is useful even for a five-dimensional input. If a sample falls in a region where many ReLU units are inactive, those units pass little derivative through the learned transformation. The addition still routes the incoming derivative directly to the block's input. The dimensional changes from five to six and back happen at the dense boundaries, where no identity addition has to line up.

## Checking the derivatives

The original numerical investigation tested softmax, individual layer Jacobians and the assembled network before comparing training curves. The standalone [gradient check](src/check_gradients.py) exercises a specific 2 → 4 → 3 dense ReLU network on five synthetic samples. It perturbs each weight and bias by ±10⁻⁵, then compares the central-difference gradient with the analytical one. The relative norm difference in a repeat run was **1.84 × 10⁻⁹**. This is a check of the dense example. Residual classifier performance is measured separately below.

## How much data reaches the optimizer?

| GMM training columns | Original held-out accuracy | Packaged model, seed 42 |
| --- | ---: | ---: |
| Full split | 97.14% | 97.28% |
| First 200 | 19.94% | 19.94% |

Both packaged runs use 500 epochs and the same validation arrays. The limited setting takes the **first** 200 columns and drops the incomplete last batch, leaving six updates per epoch. The comparison therefore changes both the available examples and the total number of optimizer steps. Its 19.94% result is close to the 20% uniform-guess reference for five classes.

![Historical training and held-out accuracy for the full Gaussian mixture experiment](assets/gaussian-mixture-training.png)

### Why the restricted run falls to 19.94%

Inspecting the actual one-hot labels changes the interpretation of the result. The first 200 GMM columns contain **198, 0, 1, 0 and 1** examples of the five classes, respectively. The full split has roughly 5,000 per class. The implementation truncates to a multiple of the batch size *before* shuffling, leaving 178 of the first class and just two examples from other classes among the 180 retained columns. The validation set contains 1,246 examples of the first class out of 6,250. Always predicting that class gives **19.936%**, numerically matching the restricted run to the displayed precision.

![Number of training examples by class in the two 200-column selections](assets/gmm-class-coverage.svg)

To test the importance of which columns reach training, a controlled rerun sampled 200 distinct column indices from the full split with NumPy's default generator and seed 42, then used the same architecture, initialization, 500 epochs, batch handling and validation arrays. The selected class counts were 40, 32, 47, 47 and 34. Held-out accuracy reached **82.61%**. Both 200-column runs perform six updates per epoch. Their difference therefore cannot be explained by the number of updates. It shows that the ordering of the supplied data makes the first-200 experiment a particularly unfavorable test of small-sample learning. A distribution across many such draws would be needed to estimate typical 200-sample performance.

To reproduce the sampling control, replace the first-200 slice in the limited branch of the training script with these two lines, then run the same limited command. The separate generator keeps model initialization on the original random stream.

```python
columns = np.random.default_rng(42).choice(x.shape[1], size=200, replace=False)
x, y = x[:, columns], y[:, columns]
```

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
