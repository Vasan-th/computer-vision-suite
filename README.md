# Computer Vision Suite — From Scratch

PyTorch implementations of core computer vision architectures — from classical CNNs to modern Vision Transformers, generative autoencoders, and contrastive image-text learning (CLIP). All models trained on real datasets (CIFAR-10, MNIST).

## Repository Structure

```
computer-vision-suite/
├── cnn_vs_vit/
│   ├── cnn_cifar10_training.py        # CNN with residual blocks (CIFAR-10)
│   └── vision_transformer_detailed.py # ViT from scratch (CIFAR-10)
├── autoencoders/
│   ├── basic_autoencoder.py           # Fully-connected autoencoder (MNIST)
│   ├── convolutional_autoencoder.py   # Conv encoder-decoder (MNIST)
│   ├── denoising_autoencoder.py       # Denoising with noise injection (MNIST)
│   └── variational_autoencoder.py     # VAE with reparameterization trick (MNIST)
└── clip/
    └── clip_training.py               # CLIP: contrastive image-text training
```

---

## Architectures

### CNN vs Vision Transformer (CIFAR-10)

**CNN** (`cnn_vs_vit/cnn_cifar10_training.py`)
```
ConvBlock:     Conv2d → BatchNorm → ReLU → Dropout
ResidualBlock: ConvBlock + skip connection (stride handling for dim change)
SimpleCNN:     3× ConvBlock → 2× ResidualBlock → GlobalAvgPool → Linear
```
- Multi-stage feature extraction with skip connections
- Batch normalization for stable training
- Global average pooling instead of flattening (reduces overfitting)

**Vision Transformer** (`cnn_vs_vit/vision_transformer_detailed.py`)
```
PatchEmbedding:    image (3, 32, 32) → patches → linear projection → positional embed
                   + learnable [CLS] token
MultiHeadAttention: Q, K, V projections → scaled dot-product → multi-head fusion
MLPBlock:           LayerNorm → Linear → GELU → Linear (feed-forward)
TransformerBlock:   Pre-norm + MHSA + Pre-norm + MLP (with residuals)
ViT:               PatchEmbed → N × TransformerBlock → CLS token → classifier
```
- Full ViT-Tiny architecture for CIFAR-10 (patch_size=4, embed_dim=128, 6 heads, 6 layers)
- Pre-norm architecture (more stable than post-norm)
- Attention map visualization to inspect learned patch relationships

---

### Autoencoder Progression (MNIST)

| Model | File | Key Idea | Parameters |
|-------|------|----------|------------|
| Basic AE | `basic_autoencoder.py` | Symmetric FC encoder-decoder, MSE reconstruction | ~1.3M |
| Conv AE | `convolutional_autoencoder.py` | Spatial hierarchy via Conv → ConvTranspose | ~0.5M |
| Denoising AE | `denoising_autoencoder.py` | Gaussian noise injection → learn to reconstruct clean | ~0.5M |
| VAE | `variational_autoencoder.py` | Probabilistic latent space, generative sampling | ~1.4M |

**VAE Key Implementation:**
```python
# Encoder outputs distribution parameters, not a point
mu     = self.fc_mu(h)       # mean of latent distribution
log_var = self.fc_var(h)     # log-variance (unconstrained)

# Reparameterization trick: z = μ + ε·exp(0.5·log_var)  where ε ~ N(0,1)
# Enables gradients to flow through the sampling operation
eps = torch.randn_like(mu)
z   = mu + eps * torch.exp(0.5 * log_var)

# Combined loss: reconstruction + KL regularization
L = MSE(x_recon, x) + β · KL(N(μ,σ²) ‖ N(0,1))
  = MSE(x_recon, x) - 0.5 · Σ(1 + log_var - μ² - exp(log_var))
```

**Denoising AE — Why it works:**
- Forces the model to learn the *manifold* of clean data, not just memorize inputs
- Input: `x_noisy = x + N(0, σ²)`; Target: original clean `x`
- Results in more robust, generalizable representations

---

### CLIP — Contrastive Image-Text Learning (`clip/clip_training.py`)

```
ImageEncoder: Conv2d stack → GlobalAvgPool → Linear projection → L2-normalized embedding
TextEncoder:  Token embedding → PositionalEncoding → Transformer → CLS token → projection
```

**Training objective:**
```python
# Symmetric contrastive loss across a batch of (image, text) pairs
image_emb = image_encoder(images)   # (B, D), L2-normalized
text_emb  = text_encoder(texts)     # (B, D), L2-normalized

logits   = image_emb @ text_emb.T * exp(log_temp)   # (B, B)
labels   = torch.arange(B)                           # diagonal = matched pairs

loss = (cross_entropy(logits, labels) + cross_entropy(logits.T, labels)) / 2
```
- Temperature is a **learned parameter** (initialized to log(1/0.07) from the original CLIP paper)
- L2 normalization on embeddings converts dot product to cosine similarity
- After training: supports zero-shot classification via `argmax(image_emb @ text_emb.T)`

---

## CNN vs ViT — Key Differences

|  | CNN | Vision Transformer |
|--|-----|-------------------|
| Inductive bias | Locality + translation equivariance | None (global attention from layer 1) |
| Architecture | Hierarchical feature maps | Flat sequence of patch tokens |
| Parameter efficiency | High (weight sharing) | Lower (needs more data) |
| Long-range dependencies | Implicit (deep stacking) | Explicit (attention at every layer) |
| Interpretability | Feature map visualization | Attention map visualization |
| Data requirements | Works on small datasets | Needs large datasets (or ViT-S/Ti configs) |

---

## Quick Start

```bash
pip install -r requirements.txt

# CNN vs ViT comparison on CIFAR-10
python cnn_vs_vit/cnn_cifar10_training.py
python cnn_vs_vit/vision_transformer_detailed.py

# Autoencoder suite on MNIST (downloads automatically)
python autoencoders/basic_autoencoder.py
python autoencoders/convolutional_autoencoder.py
python autoencoders/denoising_autoencoder.py
python autoencoders/variational_autoencoder.py

# CLIP training (uses synthetic sample data)
python clip/clip_training.py
```

Autoencoder scripts auto-download MNIST via torchvision. CNN/ViT scripts auto-download CIFAR-10.

---

## Requirements

- Python 3.8+
- PyTorch ≥ 2.0
- torchvision ≥ 0.15
- matplotlib, numpy, tqdm, Pillow
