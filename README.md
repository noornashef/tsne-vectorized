# Exact t-SNE from Scratch, Fully Vectorised

Exact t-SNE implemented from scratch in NumPy, fully vectorised: verified against finite differences and scikit-learn, benchmarked on MNIST, and extended to map new, unseen points into a fixed map.

**Same neighbourhood quality as scikit-learn's exact t-SNE, more than three times faster** (1.4 s vs 5.2 s on 1,000 MNIST digits; T(10) 0.968 for both, 10-NN accuracy 0.857 vs 0.858). It is exact yet nearly as fast as sklearn's Barnes-Hut approximation (1.4 s vs 1.2 s), and reaches a better (lower) KL than it (0.906 vs 0.924 over three seeds).

**[Read the notebook on nbviewer](https://nbviewer.org/github/noornashef/tsne-vectorized/blob/main/tsne_vectorized.ipynb)** (renders the math reliably).

![Our exact t-SNE map of 1,000 MNIST digits next to sklearn's Barnes-Hut map](assets/mnist_map_ours_vs_sklearn_barnes_hut.png)
*Our exact t-SNE (left) and sklearn's Barnes-Hut (right) on the same 1,000 MNIST digits, same seed and schedule: the same digit groups and confusions.*

## Highlights

- **More than three times faster than sklearn's exact method, at the same neighbourhood quality.** On 1,000 MNIST digits a complete fit took 1.4 s against 5.2 s, and an iteration 1.43 ms against 5.15 ms (3.6 times faster), on our laptop. Trustworthiness T(10) is 0.968 for both and 10-NN accuracy 0.857 against 0.858; under one common P, the KL is 0.912 against 0.908.
- **Correct gradient.** The analytic gradient matches central finite differences of the directly computed KL with relative errors of 3.0e-09, 9.3e-10 and 2.1e-10 for 1-, 2- and 3-D maps; 25 of 25 sanity checks pass.
- **Same optimiser as sklearn.** Started from the same map, our optimiser and sklearn's take identical steps up to rounding: the largest difference in pairwise map distances, relative to the map's diameter, is 1.1e-14 after 1 update and 5.9e-14 after 10.
- **Measured scaling.** On our laptop, our time per iteration grows with an exponent of 1.95 between N = 1000 and 2000, as expected for O(N^2) work.
- **Mapping new points.** 1,000 unseen test digits are placed into the fixed map in 0.7 s. They keep 0.480 of their 10 input neighbours (NP@10), more than every baseline, and a 10-NN classifier on the map labels them with accuracy 0.864.

## What is inside

The notebook [`tsne_vectorized.ipynb`](tsne_vectorized.ipynb) has five parts.

### 1. Design and theory
The algorithm at a glance, the design choices, and the derivation from SNE through symmetric SNE to t-SNE, ending in the gradient in matrix form, `G = 4 (diag(W 1) - W) Y` with `W = (P - Q) ∘ K`. Also covered: complexity, numerical stability, every hyperparameter, the optimisation strategy, limitations and use cases.

### 2. Implementation
`CustomTSNE` is a self-contained class that needs only NumPy and the standard library, with an sklearn-style API (`fit_transform`, `transform`, `kl_divergence_`, `n_iter_`, ...).
- **Vectorisation.** No Python loop runs over points or pairs. The kernel `1 + |y_a - y_b|^2` is one matrix product of augmented factors; the gradient is `4 * (W.sum(1)[:, None] * Y - W @ Y)`; the N x N buffers are allocated once per fit and overwritten in place. The perplexity calibration is a bisection on all N values of `beta_i` at once.
- **Numerical stability.** Distances are shifted by their row minimum before the exponential, `p_ij` is floored at machine epsilon, and the KL is computed without ever forming `log q_ij`.
- **Optimiser.** The original paper's scheme with scikit-learn's constants: learning rate 200, momentum 0.5 then 0.8, per-coordinate gains, early exaggeration 12 for 250 iterations, and the same initial draw as sklearn's `init='random'`.
- **Precision.** float64 by default: at a converged map, float32 changed the gradient by a relative error of 3.1e-02, above the threshold of 1e-3 fixed in advance.

### 3. Data and demonstration on MNIST
1,000 training and 1,000 test digits (stratified, disjoint), pixels scaled to [0, 1], PCA to 50 components (83.5% of the variance). A 10-NN classifier reaches 0.862 accuracy in PCA-50 but 0.357 on the first two principal components: the neighbourhood structure is there, but a linear 2-D view does not show it.

![First two principal components of the 1,000 training digits](assets/pca_first_two_components_baseline.png)
*The linear baseline that t-SNE improves on: the first two principal components hold 16.8% of the variance, and only 1 and part of 0 stand apart; a 10-NN classifier on these two coordinates reaches 0.357 accuracy.*

The perplexity is checked with a label-free score fixed in advance, AUC_log(R_NX) (Lee et al., 2015):

| perplexity | runs | AUC_log R_NX | T(10) | 10-NN acc. |
|---|---|---|---|---|
| 5 | 1 | 0.479 | 0.960 | 0.838 |
| **15** | 3 | **0.494 (0.002)** | 0.968 (0.000) | 0.849 (0.007) |
| 30 | 2 | 0.463 (0.013) | 0.966 (0.002) | 0.844 (0.001) |
| 50 | 1 | 0.464 | 0.964 | 0.842 |

*Mean (standard deviation over seeds) where a perplexity has several runs.* The planned default of 30 trails 15 by 0.030, or 4.1 pooled seed standard deviations, so the notebook uses 15 throughout.

![Perplexity check: maps at perplexity 5, 15, 30 and 50, R_NX curves and the check](assets/perplexity_check_maps_and_rnx.png)
*Top: one map per perplexity (seed 42); 5 breaks every digit into small islands, 50 compacts the map until neighbouring digits touch. Bottom: R_NX(k) at every neighbourhood size, and the check: 15 has the best mean AUC_log(R_NX), and 30 is 4.1 seed standard deviations below it, beyond the limit of 1.*

### 4. Comparison with scikit-learn
Same PCA-50 input and settings (perplexity 15, `init='random'`, learning rate 200, 1,000 iterations, early exaggeration 12), seed 42:

| method | time (s) | KL under our P | T(10) | 10-NN acc. |
|---|---|---|---|---|
| PCA, first 2 components | | | 0.742 | 0.357 |
| CustomTSNE (exact) | 1.4 | 0.912 | 0.968 | 0.857 |
| sklearn exact | 5.2 | 0.908 | 0.968 | 0.858 |
| sklearn Barnes-Hut | 1.2 | 0.933 | 0.969 | 0.848 |

![KL divergence during the fit: ours, sklearn exact and Barnes-Hut](assets/kl_curves_ours_vs_sklearn.png)
*Both exact runs start from the same map. Once the true P takes over at update 250, the KL falls steeply and levels off; the two exact curves end close together, at 0.912 (ours) and 0.908 (sklearn exact), a final gap of 0.004, of the order of the 0.005 standard deviation of our final KL over seeds. The Barnes-Hut curve is an approximate KL under a sparse P, shown for its shape only.*

Over seeds 42 to 44, our maps keep the lower KL under the common P (0.906 ± 0.005 against 0.924 ± 0.008 for Barnes-Hut). The notebook also runs a lockstep check against sklearn's private optimiser, and measures time per iteration against N:

![Time per gradient iteration against N](assets/runtime_per_iteration_vs_n.png)
*Time per gradient iteration on our laptop: ours grows roughly like N^2, Barnes-Hut much more slowly; sklearn's exact method was timed at N = 1,000 only.*

### 5. Mapping new points
t-SNE returns coordinates, not a function of x, so `transform` places each new point by minimising its own KL divergence, `C_m = KL(P_m || Q_m)`, against the fixed training map. The training map never moves and new points never interact, so a point's placement does not depend on the order or batch it comes in (tested in the notebook, which also states the floating-point limits of this guarantee). Each point is descended from two starts (the affinity-weighted mean of its neighbours' positions, and its nearest neighbour's position) with a monotone step-size rule, and the end with the lower `C_m` is kept.

The measure is out-of-sample neighbourhood preservation NP@k: the share of a new point's k nearest training points in the input that are also among its k nearest training points in the map. On the 1,000 test digits:

| placement | NP@10 | 10-NN acc. | mean C_m |
|---|---|---|---|
| random, uniform in the map's bounding box | 0.006 | 0.101 | 5.518 |
| nearest-neighbour copy | 0.442 | 0.862 | 1.419 |
| affinity-weighted mean, no descent | 0.357 | 0.779 | 2.089 |
| descent from the weighted mean | 0.464 | 0.856 | 1.391 |
| descent from the nearest neighbour | 0.473 | 0.862 | 1.290 |
| **ours: lower C_m of the two descents** | **0.480** | **0.864** | **1.271** |
| reference: training points in their own map | 0.541 | | |
| reference: 10-NN classifier in PCA-50 space | | 0.901 | |

In a self-consistency check, 300 training points are re-embedded. Duplicates of points still in the reference return to a median of 0.157 neighbour gaps from their fitted positions. Points removed from the reference land within one neighbour gap for a share of 0.683, and within five for 0.927.

![Self-consistency: distance of re-embedded training points from their fitted positions](assets/self_consistency_reembedded_probes.png)
*Re-embedded training points: (a) duplicates return to within a fraction of a neighbour gap (median 0.157 gaps); (b) held-out probes end closer to their fitted positions after descent (median 0.605 gaps) than from either start (nearest neighbour 1.206, weighted mean 4.373).*

![1,000 test digits placed into the fixed training map](assets/out_of_sample_test_digits_in_fixed_map.png)
*The 1,000 test digits (stars) placed into the fixed map of the 1,000 training digits, coloured by their true digit.*

![The 16 most confidently misplaced test digits](assets/misplaced_test_digits_gallery.png)
*The 16 most confidently misplaced test digits (true → placed digit). Of the 136 test digits the map misplaces, 73 are also misclassified by a 10-NN classifier in the 50-dimensional input; the most frequent confusion is 4 → 9 (18 digits). The thumbnails document what these errors look like; they do not explain them.*

## Trade-offs and limitations

- **Exact, so quadratic.** Time and memory per iteration are O(N^2): one float64 N x N matrix takes 32 MB at N = 2000, and would take about 39 GB for all 70,000 MNIST images. Exact t-SNE therefore needs a subsample, which is why large-scale implementations use the Barnes-Hut approximation.
- **Barnes-Hut scales better.** A complete Barnes-Hut fit was already faster at 1,000 points (1.2 s against 1.4 s). Per iteration, its cost grew with an exponent of 0.77 against our 1.95, and was below ours at 1,500 and 2,000 points.
- **Barnes-Hut scores higher on cluster metrics.** Over three seeds its V-measure is 0.645 ± 0.006 against 0.618 ± 0.018 for ours, and its silhouette 0.227 ± 0.005 against 0.205 ± 0.013. A likely but untested cause is its sparse P, which drops the weaker long-range attraction and tends to give tighter, more separated clusters.
- **Scope.** Every complete fit uses the same 1,000 MNIST training digits, with at most three seeds per setting; absolute times come from our laptop (Apple M5 Max, two BLAS threads). As with any t-SNE map, cluster sizes and the gaps between clusters are not properties of the data.

## How to run

Requires Python 3.12. `requirements.txt` pins the library versions printed by the notebook's setup cell, plus Jupyter.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook tsne_vectorized.ipynb
```

On the first run the notebook downloads `mnist.npz` (11 MB), verifies its SHA-256 checksum and caches it in `data/`; if the download fails or exceeds a 30 s deadline, it falls back to OpenML. The whole notebook took 28 s on our laptop.

## Author

Noor Nashef · [LinkedIn](https://www.linkedin.com/in/noornashef)

## References

- L. van der Maaten and G. Hinton. Visualizing Data using t-SNE. *Journal of Machine Learning Research*, 9:2579–2605, 2008.
- J. A. Lee, D. H. Peluffo-Ordóñez and M. Verleysen. Multi-scale similarities in stochastic neighbour embedding: Reducing dimensionality while preserving both local and global structure. 2015.
- M. Wattenberg, F. Viégas and I. Johnson. How to Use t-SNE Effectively. 2016.
- scikit-learn, [`sklearn.manifold.TSNE`](https://scikit-learn.org/stable/modules/generated/sklearn.manifold.TSNE.html).
