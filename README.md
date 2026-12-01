# MiniDiffusion — A Denoising Diffusion Model

A from-scratch implementation of a Denoising Diffusion Probabilistic Model (DDPM) for unconditional handwritten digit generation on MNIST.

Built entirely using PyTorch layers and tensor operations, without Hugging Face Diffusers, pretrained diffusion models or pre-built diffusion pipelines.

The model learns to reverse a gradual Gaussian noising process, transforming random noise into recognizable handwritten digits through iterative denoising.

## Project Objective

The purpose of MiniDiffusion is to understand and implement the mathematical and engineering foundations of diffusion-based generative models without relying on high-level diffusion libraries.

The project covers the complete machine learning development lifecycle, from mathematical implementation and neural network design to GPU training, held-out evaluation, inference, automated testing and experimental visualization.

## Features

- Custom time-conditioned U-Net implemented from scratch.
- Forward Gaussian diffusion with a linear variance schedule.
- Sinusoidal timestep embeddings.
- Residual convolutional blocks and skip connections.
- Analytical DDPM reverse diffusion sampling.
- GPU-accelerated training with automatic device selection.
- Training and held-out noise prediction loss tracking.
- Model checkpoint saving and loading.
- Forward and reverse diffusion visualizations.
- Reproducible sampling using random seeds.
- Automated unit tests.

## Experimental Results

The model was successfully trained on 60,000 MNIST handwritten digit images over 20 epochs using an NVIDIA RTX 4060 Laptop GPU.

| Parameter | Value |
|---|---|
| Dataset | MNIST |
| Training images | 60,000 |
| Held-out evaluation images | 2,048 |
| Image resolution | 28 × 28 |
| Training epochs | 20 |
| Batch size | 64 |
| Diffusion timesteps | 1,000 |
| Noise schedule | Linear |
| GPU | NVIDIA RTX 4060 Laptop GPU |
| GPU memory | 8 GB |
| Framework | PyTorch 2.9.1 |
| CUDA build | 12.8 |
| Python version | 3.12 |
| Final training MSE | 0.02310 |
| Final held-out MSE | 0.02238 |
| Training loss reduction | Approximately 54% |
| Generated samples | 64 |

### Generated Samples

The trained model generates handwritten digits directly from Gaussian noise without receiving digit labels or reference images during inference.

The following grid contains 64 samples generated after 20 epochs of training.

![Generated handwritten digits](examples/generated.png)

The generated samples exhibit recognizable digit structures, varying handwriting styles, stroke thicknesses and orientations. Some samples remain ambiguous or malformed, reflecting the limitations of the small model and training configuration.

### Reverse Diffusion

Starting from Gaussian noise, the trained U-Net repeatedly predicts the noise present in an image at each timestep.

The reverse diffusion algorithm uses these predictions to gradually recover meaningful image structures over 1,000 denoising steps.

![Reverse diffusion process](examples/denoising.png)

Each row represents a generated sample tracked throughout the reverse diffusion process. Recognizable digit structures emerge during the later stages of denoising.

### Forward Diffusion

The forward process progressively corrupts an original MNIST image by introducing Gaussian noise according to the predefined variance schedule.

![Forward diffusion process](examples/forward.png)

As the timestep increases, the original image gradually loses its structure and approaches Gaussian noise.

### Training Performance

![Training and held-out loss](examples/loss.png)

Both training and held-out noise prediction losses decrease substantially across the 20 training epochs.

- Initial training MSE: approximately 0.050.
- Final training MSE: 0.02310.
- Final held-out MSE: 0.02238.
- Approximate training loss reduction: 54%.

The training and held-out losses remain close throughout training, with no obvious evidence of substantial overfitting in the recorded noise prediction metric.

Improvements gradually plateau toward the final epochs, suggesting diminishing returns under the current training configuration.

The recorded losses are available in [examples/loss.csv](examples/loss.csv).

## Architecture

The noise predictor is a custom time-conditioned U-Net implemented using standard PyTorch layers.

The architecture includes:

- Sinusoidal timestep embeddings.
- Residual convolutional blocks.
- Group Normalization.
- SiLU activation functions.
- Downsampling and upsampling layers.
- Encoder-to-decoder skip connections.

The spatial resolution decreases from 28 × 28 to 14 × 14 to 7 × 7 before being reconstructed back to 28 × 28.

```mermaid
flowchart TD
    A["Noisy image: 1 × 28 × 28"] --> B["Encoder: 28 × 28"]
    B --> C["Encoder: 14 × 14"]
    C --> D["Bottleneck: 7 × 7"]
    D --> E["Decoder: 14 × 14"]
    E --> F["Decoder: 28 × 28"]
    F --> G["Predicted noise: 1 × 28 × 28"]

    B -. Skip connection .-> F
    C -. Skip connection .-> E

    T["Sinusoidal timestep embedding"] --> B
    T --> C
    T --> D
    T --> E
    T --> F
```

The U-Net receives two inputs:

1. A noisy image at timestep `t`.
2. The corresponding diffusion timestep.

It outputs a prediction of the Gaussian noise present in the input image, with one predicted noise value per pixel.

Digit labels are not used during training or inference, making this an unconditional generative model.

## Mathematics

### Forward Diffusion

The forward diffusion process uses a linear variance schedule, where beta increases from 0.0001 to 0.02 across 1,000 timesteps.

Define:

```math
\alpha_t = 1 - \beta_t
```

```math
\bar{\alpha}_t = \prod_{s=1}^{t}\alpha_s
```

A noisy image at an arbitrary timestep can be sampled directly using:

```math
x_t = \sqrt{\bar{\alpha}_t}x_0 +
\sqrt{1-\bar{\alpha}_t}\epsilon
```

where:

- `x_0` is the original clean image.
- `x_t` is the noisy image at timestep `t`.
- `epsilon` is sampled from a standard Gaussian distribution.
- `alpha_bar_t` controls how much original image information is retained.

This formulation allows training to sample arbitrary diffusion timesteps without explicitly simulating every preceding noise step.

### Training Objective

The U-Net learns to predict the Gaussian noise introduced during the forward process.

The training objective is mean squared error between the actual noise and the predicted noise:

```math
\mathcal{L} =
\mathbb{E}_{x_0,t,\epsilon}
\left[
\left\|
\epsilon-\epsilon_\theta(x_t,t)
\right\|^2
\right]
```

For each training batch:

1. Load clean MNIST images.
2. Sample a random diffusion timestep for each image.
3. Generate Gaussian noise.
4. Construct the noisy images using the forward diffusion equation.
5. Predict the noise using the U-Net.
6. Calculate mean squared error.
7. Update the network parameters through backpropagation.

### Reverse Diffusion

During inference, sampling begins with pure Gaussian noise.

At each reverse timestep, the model predicts the noise present in the current image. An estimate of the original clean image is reconstructed using:

```math
\hat{x}_0 =
\frac{x_t-\sqrt{1-\bar{\alpha}_t}
\epsilon_\theta(x_t,t)}
{\sqrt{\bar{\alpha}_t}}
```

The estimated clean image is clipped to the training range `[-1, 1]`.

The analytical DDPM posterior coefficients are then used to compute the reverse mean and variance.

Gaussian noise scaled by the posterior variance is added at each reverse step except the final step, where the clean estimate is returned.

Repeating this process across all 1,000 timesteps transforms an initial Gaussian noise sample into a generated handwritten digit.

The implementation uses zero-based timestep indices internally. Visualization labels represent the number of remaining forward diffusion steps.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core implementation |
| PyTorch | Neural network architecture and tensor operations |
| Torchvision | MNIST dataset loading and preprocessing |
| CUDA | GPU-accelerated training and inference |
| NumPy | Numerical operations |
| Matplotlib | Generated image and loss visualizations |
| Pytest | Automated unit testing |
| Git | Version control |

## Repository Structure

```text
MiniDiffusion/
├── minidiffusion/
│   ├── __init__.py
│   ├── model.py              # Custom time-conditioned U-Net
│   ├── diffusion.py          # Noise scheduler, loss and reverse sampler
│   └── utils.py              # Device selection, seeds and plotting
├── tests/
│   └── test_diffusion.py     # Automated unit tests
├── examples/
│   ├── generated.png         # 64 generated handwritten digits
│   ├── denoising.png         # Reverse diffusion visualization
│   ├── forward.png           # Forward diffusion visualization
│   ├── loss.png              # Training and held-out loss curves
│   └── loss.csv              # Recorded training metrics
├── train.py                  # Model training pipeline
├── sample.py                 # Image generation pipeline
├── visualize_forward.py      # Forward diffusion visualization
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

### Prerequisites

- Python 3.11 or 3.12.
- Git.
- NVIDIA GPU recommended for training.
- Compatible NVIDIA drivers for CUDA acceleration.

### Windows — PowerShell

Clone the repository or download it as a ZIP and extract it.

Open a terminal inside the MiniDiffusion folder containing `train.py`.

Create a virtual environment:

```powershell
py -3.12 -m venv .venv
```

Install the required dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Using the virtual environment's Python executable directly avoids PowerShell activation restrictions.

Alternatively, activate the environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

### GPU Acceleration

For NVIDIA GPU acceleration, install a compatible CUDA-enabled PyTorch build.

The configuration used for the reported experimental results was PyTorch 2.9.1 with CUDA 12.8:

```powershell
.\.venv\Scripts\python.exe -m pip uninstall torch torchvision -y
.\.venv\Scripts\python.exe -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
```

For other hardware configurations, refer to the official PyTorch installation guide:

https://pytorch.org/get-started/locally/

Verify GPU availability:

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"
```

Display the detected GPU:

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.get_device_name(0))"
```

The program automatically selects CUDA, Apple MPS or CPU.

Device selection can also be overridden using `--device cpu` or `--device cuda`.

### macOS and Linux

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Replace the Windows Python executable path in the following commands with `python` when using an activated environment.

## Running the Project

### 1. Run Automated Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The automated tests cover:

- Noise schedule monotonicity.
- Forward diffusion mathematical correctness.
- U-Net input and output dimensions.
- Neural network backpropagation and optimizer updates.
- Reverse diffusion sampling.

### 2. Visualize Forward Diffusion

```powershell
.\.venv\Scripts\python.exe visualize_forward.py
```

MNIST is downloaded automatically on the first run.

Output:

```text
outputs/forward.png
```

### 3. Train the Model

To reproduce the reported experimental configuration:

```powershell
.\.venv\Scripts\python.exe train.py --epochs 20 --batch-size 64
```

The training pipeline automatically:

- Downloads and loads MNIST.
- Preprocesses and normalizes the images.
- Samples random diffusion timesteps.
- Trains the custom U-Net.
- Evaluates held-out noise prediction loss.
- Saves model checkpoints.
- Records training metrics.
- Generates loss curves.

For GPUs with limited memory:

```powershell
.\.venv\Scripts\python.exe train.py --epochs 20 --batch-size 32
```

For a quick functionality test:

```powershell
.\.venv\Scripts\python.exe train.py --epochs 1 --limit 512 --base 8 --batch-size 32 --out smoke_outputs
```

The quick test verifies functionality but is not intended to produce high-quality generated images.

Training on CPU is supported but may be considerably slower.

### 4. Generate Handwritten Digits

After training, generate 64 handwritten digit samples:

```powershell
.\.venv\Scripts\python.exe sample.py --n 64
```

The script loads the saved model checkpoint and performs reverse diffusion across all training timesteps.

To generate a different set of samples:

```powershell
.\.venv\Scripts\python.exe sample.py --n 64 --seed 456
```

To sample from the quick functionality test checkpoint:

```powershell
.\.venv\Scripts\python.exe sample.py --checkpoint smoke_outputs/checkpoint.pt --out smoke_outputs --n 4
```

### 5. Inspect the Results

The following files are automatically generated:

| Output | Description |
|---|---|
| `outputs/checkpoint.pt` | Trained model weights and architecture/schedule settings |
| `outputs/loss.csv` | Training and fixed-noise held-out MSE per epoch |
| `outputs/loss.png` | Training and held-out loss curves |
| `outputs/forward.png` | Original image progressively corrupted by Gaussian noise |
| `outputs/generated.png` | Grid of generated handwritten digits |
| `outputs/denoising.png` | Generated samples tracked throughout reverse diffusion |

The checkpoint is overwritten after each epoch.

Optimizer state is not saved, so the checkpoint is not intended for exact training resumption.

The `examples/` directory contains the experimental results from the completed 20-epoch training run.

## Design Decisions

### Custom U-Net

A U-Net architecture was selected because its encoder-decoder structure and skip connections allow the network to combine global image information with local spatial details.

### Noise Prediction

Rather than directly predicting clean images, the network predicts the Gaussian noise introduced during forward diffusion, following the DDPM formulation.

### Random Timestep Training

Each training image is assigned a randomly sampled timestep. The closed-form forward diffusion equation generates its noisy representation directly, avoiding the computational expense of simulating all preceding diffusion steps.

### Unconditional Generation

The model does not receive digit labels. It learns the overall distribution of MNIST handwritten digits rather than generating a specifically requested digit.

### Held-out Evaluation

The held-out metric is calculated using the first 2,048 images from the official MNIST test dataset.

A fixed-noise evaluation procedure provides a consistent noise prediction diagnostic across training epochs.


## Reproducibility

The reported results were obtained using:

- Python 3.12.
- PyTorch 2.9.1 with CUDA 12.8.
- Torchvision 0.24.1.
- NVIDIA GeForce RTX 4060 Laptop GPU.
- 20 training epochs.
- Batch size of 64.
- A 1,000-step linear diffusion schedule.

Random seed utilities are included to support reproducible experiments.

Exact numerical results may vary across hardware, software versions and nondeterministic GPU operations.

The dataset, virtual environment, model checkpoints and automatically generated output directories are excluded from Git through `.gitignore`.

## Reference

Jonathan Ho, Ajay Jain and Pieter Abbeel.

**Denoising Diffusion Probabilistic Models (2020).**

Advances in Neural Information Processing Systems.

https://arxiv.org/abs/2006.11239


