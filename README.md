# Diffusion for MedMNIST at 28 × 28

A PyTorch and Google Colab assessment project on synthetic image generation. The main experiment compares a residual CNN denoiser with an attention-based U-Net on BloodMNIST. The notebook also includes DermaMNIST experiments and an exponential moving average (EMA) extension for the BloodMNIST U-Net.

## Run in Google Colab

1. Download [assessment_derma_ema.ipynb](assessment_derma_ema.ipynb) and open it in Google Colab.
2. Select a GPU runtime if available.
3. Run the setup cells to install MedMNIST, download the datasets and load the course benchmark files.
4. Run the remaining cells in order. The notebook prints training losses and feature scores, displays generated samples and exports the BloodMNIST CNN samples as `diffusion_samples.npz`.

The notebook uses PyTorch, Torchvision, NumPy, Matplotlib and MedMNIST. Dataset and benchmark downloads require internet access.

## Method

The models train on 28 × 28 RGB images scaled to [-1, 1]. For each training image, the code selects one of 100 timesteps and adds Gaussian noise using the diffusion schedule. The denoiser receives the noisy image and timestep. Mean squared error (MSE) measures the difference between the predicted and added noise.

The residual CNN processes features at a fixed spatial resolution. The U-Net processes features at multiple scales and uses skip connections and bottleneck attention. For generation, the DDIM sampler starts from Gaussian noise and takes 20 steps. Each benchmark run uses 256 generated images. The notebook averages the RGB channels before feature scoring and exports the CNN samples in RGB with shape `(256, 3, 28, 28)`.

## BloodMNIST baseline comparison

These results come from the saved 10-epoch runs in the notebook.

| Denoiser | Final training MSE ↓ | Feature MMD² ↓ | Feature diversity |
| --- | ---: | ---: | ---: |
| Residual CNN | 0.028811 | 0.1959 | 0.788 |
| Attention-based U-Net | 0.025720 | 0.3977 | 0.749 |

The U-Net had lower training noise-prediction error. The CNN's generated samples matched the benchmark reference more closely in feature space and showed greater feature variability in this run.

## EMA extension

The notebook maintains a copy of the BloodMNIST U-Net weights with EMA decay 0.999 and updates it after each optimizer step. The regular and EMA weights come from the same training run. Both versions use the same starting noise, 20 DDIM steps and 256 samples. The saved **Compare regular and EMA weights** output reports the following scores.

| U-Net weights | Feature MMD² ↓ | Feature diversity |
| --- | ---: | ---: |
| Regular | 0.3977 | 0.749 |
| EMA | 0.2810 | 0.246 |

In this run, EMA improved the match to the reference in feature space and reduced feature diversity.

## Scope and attribution

This is an academic experiment using [MedMNIST](https://medmnist.com/). Feature scores and sample grids describe performance on the benchmark. Clinical suitability, memorization and formal privacy guarantees were outside the scope of the evaluation.

The feature scorer and reference assets come from the [course benchmark repository](https://github.com/jamie-duell/interactive_coding-main).
