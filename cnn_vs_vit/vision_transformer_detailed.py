#!/usr/bin/env python3
"""
Vision Transformer (ViT) Implementation and Analysis
===================================================

This script provides a detailed understanding of Vision Transformers by:
1. Implementing the complete ViT architecture from scratch
2. Breaking down each component (patch embedding, self-attention, MLP blocks)
3. Visualizing attention maps and patch embeddings
4. Training on CIFAR-10 dataset
5. Analyzing the model's behavior step-by-step

Author: Vision Transformer Analysis
Date: 2025
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
import math

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Set matplotlib backend for better compatibility
plt.switch_backend('Agg')  # Use non-interactive backend for server environments

class PatchEmbedding(nn.Module):
    """
    Patch Embedding Layer
    
    This is the first crucial step in ViT where we:
    1. Split the image into fixed-size patches (e.g., 16x16)
    2. Flatten each patch into a 1D vector
    3. Project each patch to a higher dimensional space using linear projection
    4. Add positional embeddings to preserve spatial information
    """
    def __init__(self, img_size=32, patch_size=4, in_channels=3, embed_dim=128):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.n_patches = (img_size // patch_size) ** 2
        
        # Linear projection layer: (patch_size² * in_channels) -> embed_dim
        self.proj = nn.Linear(patch_size * patch_size * in_channels, embed_dim)
        
        # Learnable positional embeddings
        self.pos_embed = nn.Parameter(torch.randn(1, self.n_patches + 1, embed_dim))
        
        # CLS token for classification (similar to BERT)
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        
    def forward(self, x):
        batch_size = x.shape[0]
        
        # Split image into patches
        # x: (B, C, H, W) -> (B, n_patches, patch_size² * C)
        x = x.unfold(2, self.patch_size, self.patch_size).unfold(3, self.patch_size, self.patch_size)
        x = x.contiguous().view(batch_size, self.n_patches, -1)
        
        # Project patches to embedding space
        x = self.proj(x)  # (B, n_patches, embed_dim)
        
        # Prepend CLS token (ensure same device as input)
        cls_tokens = self.cls_token.expand(batch_size, -1, -1).to(x.device)
        x = torch.cat([cls_tokens, x], dim=1)  # (B, n_patches + 1, embed_dim)
        
        # Add positional embeddings (ensure same device as input)
        x = x + self.pos_embed.to(x.device)
        
        return x

class MultiHeadSelfAttention(nn.Module):
    """
    Multi-Head Self-Attention Mechanism
    
    This is the core component that allows the model to:
    1. Learn relationships between different patches
    2. Focus on relevant parts of the image
    3. Capture both local and global dependencies
    
    Key concepts:
    - Query (Q), Key (K), Value (V) matrices
    - Attention weights: softmax(QK^T / sqrt(d_k))
    - Multi-head attention allows different attention patterns
    """
    def __init__(self, embed_dim, num_heads, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        
        # Linear projections for Q, K, V
        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        batch_size, seq_len, embed_dim = x.shape
        
        # Generate Q, K, V matrices
        qkv = self.qkv(x)  # (B, seq_len, 3 * embed_dim)
        qkv = qkv.reshape(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, num_heads, seq_len, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Compute attention scores
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention to values
        context = torch.matmul(attn_weights, v)  # (B, num_heads, seq_len, head_dim)
        
        # Reshape and project back
        context = context.transpose(1, 2).contiguous()  # (B, seq_len, num_heads, head_dim)
        context = context.reshape(batch_size, seq_len, embed_dim)
        output = self.proj(context)
        
        return output, attn_weights

class MLPBlock(nn.Module):
    """
    Multi-Layer Perceptron Block
    
    This consists of:
    1. Linear layer with expansion (usually 4x)
    2. GELU activation (smoother than ReLU)
    3. Dropout for regularization
    4. Linear layer with projection back to original dimension
    """
    def __init__(self, embed_dim, mlp_ratio=4, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(embed_dim, int(embed_dim * mlp_ratio))
        self.act = nn.GELU()
        self.fc2 = nn.Linear(int(embed_dim * mlp_ratio), embed_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x

class TransformerBlock(nn.Module):
    """
    Complete Transformer Block
    
    Each block consists of:
    1. Layer Normalization
    2. Multi-Head Self-Attention
    3. Residual connection
    4. Layer Normalization
    5. MLP Block
    6. Residual connection
    
    This creates the core building block of the Vision Transformer.
    """
    def __init__(self, embed_dim, num_heads, mlp_ratio=4, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = MLPBlock(embed_dim, mlp_ratio, dropout)
        
    def forward(self, x):
        # Self-attention with residual connection
        attn_output, attn_weights = self.attn(self.norm1(x))
        x = x + attn_output
        
        # MLP with residual connection
        mlp_output = self.mlp(self.norm2(x))
        x = x + mlp_output
        
        return x, attn_weights

class VisionTransformer(nn.Module):
    """
    Complete Vision Transformer Architecture
    
    The full pipeline:
    1. Patch Embedding: Convert image to sequence of patch embeddings
    2. Transformer Blocks: Process sequence through multiple attention layers
    3. Classification Head: Final MLP for class prediction
    """
    def __init__(self, img_size=32, patch_size=4, in_channels=3, num_classes=10,
                 embed_dim=128, depth=6, num_heads=8, mlp_ratio=4, dropout=0.1):
        super().__init__()
        
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        self.dropout = nn.Dropout(dropout)
        
        # Stack of transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(depth)
        ])
        
        # Final layer normalization
        self.norm = nn.LayerNorm(embed_dim)
        
        # Classification head
        self.head = nn.Linear(embed_dim, num_classes)
        
        # Initialize weights
        self.apply(self._init_weights)
        
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                torch.nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            torch.nn.init.constant_(m.bias, 0)
            torch.nn.init.constant_(m.weight, 1.0)
            
    def forward(self, x, return_attention=False):
        # Patch embedding
        x = self.patch_embed(x)
        x = self.dropout(x)
        
        attention_weights = []
        
        # Pass through transformer blocks
        for block in self.blocks:
            x, attn_weights = block(x)
            attention_weights.append(attn_weights)
        
        # Final normalization
        x = self.norm(x)
        
        # Use CLS token for classification
        cls_token = x[:, 0]
        logits = self.head(cls_token)
        
        if return_attention:
            return logits, attention_weights
        return logits

def visualize_patches(image, patch_size=4):
    """Visualize how an image is split into patches"""
    # Ensure image is on CPU and convert to numpy for visualization
    if torch.is_tensor(image):
        image = image.detach().cpu()
    
    plt.figure(figsize=(12, 8))
    
    # Original image
    plt.subplot(1, 2, 1)
    # Handle normalization for visualization
    img_display = image.permute(1, 2, 0)
    img_display = torch.clamp(img_display, 0, 1)  # Clamp to [0, 1] range
    plt.imshow(img_display)
    plt.title('Original Image')
    plt.axis('off')
    
    # Patches
    plt.subplot(1, 2, 2)
    patches = image.unfold(1, patch_size, patch_size).unfold(2, patch_size, patch_size)
    patches = patches.contiguous().view(-1, 3, patch_size, patch_size)
    
    # Create grid of patches
    n_patches = patches.shape[0]
    grid_size = int(math.ceil(math.sqrt(n_patches)))
    
    for i in range(n_patches):
        row = i // grid_size
        col = i % grid_size
        plt.subplot(grid_size, grid_size, i + 1)
        patch_display = patches[i].permute(1, 2, 0)
        patch_display = torch.clamp(patch_display, 0, 1)  # Clamp to [0, 1] range
        plt.imshow(patch_display)
        plt.axis('off')
        plt.title(f'Patch {i}')
    
    plt.tight_layout()
    plt.savefig('patches_visualization.png', dpi=150, bbox_inches='tight')
    plt.close()  # Close figure to free memory

def visualize_attention_weights(attention_weights, layer_idx=0):
    """Visualize attention weights for a specific layer"""
    # Get attention weights for the first batch, first head
    attn = attention_weights[layer_idx][0, 0].detach().cpu().numpy()
    
    plt.figure(figsize=(10, 8))
    plt.imshow(attn, cmap='viridis')
    plt.colorbar()
    plt.title(f'Attention Weights - Layer {layer_idx}, Head 0')
    plt.xlabel('Key Position')
    plt.ylabel('Query Position')
    
    # Add patch labels
    n_patches = attn.shape[0] - 1  # -1 for CLS token
    patch_labels = ['CLS'] + [f'P{i}' for i in range(n_patches)]
    plt.xticks(range(len(patch_labels)), patch_labels)
    plt.yticks(range(len(patch_labels)), patch_labels)
    
    plt.tight_layout()
    plt.savefig(f'attention_layer_{layer_idx}.png', dpi=150, bbox_inches='tight')
    plt.close()  # Close figure to free memory

def analyze_model_behavior(model, dataloader, device):
    """Analyze how the model processes images step by step"""
    model.eval()
    
    with torch.no_grad():
        # Get a batch of images
        images, labels = next(iter(dataloader))
        images = images.to(device)
        
        # Forward pass with attention weights
        logits, attention_weights = model(images, return_attention=True)
        
        # Analyze patch embeddings
        patch_embed = model.patch_embed(images)
        print(f"Patch embedding shape: {patch_embed.shape}")
        print(f"Number of patches: {patch_embed.shape[1] - 1}")  # -1 for CLS token
        
        # Analyze attention patterns
        print(f"\nAttention weights shapes:")
        for i, attn in enumerate(attention_weights):
            print(f"Layer {i}: {attn.shape}")
        
        # Show attention visualization for first few layers
        for i in range(min(3, len(attention_weights))):
            visualize_attention_weights(attention_weights, i)
        
        # Show patch visualization for first image
        visualize_patches(images[0].cpu())

def train_model(model, train_loader, val_loader, device, num_epochs=10):
    """Train the Vision Transformer"""
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    
    # Enable mixed precision for better performance (skip for MPS due to compatibility)
    use_amp = device.type != 'mps' and hasattr(torch, 'amp')
    if use_amp:
        scaler = torch.cuda.amp.GradScaler()
        print("Using mixed precision training")
    else:
        scaler = None
        print("Mixed precision not available for this device")
    
    train_losses = []
    val_accuracies = []
    best_val_acc = 0.0
    patience = 3
    patience_counter = 0
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        train_loss = 0
        for batch_idx, (data, target) in enumerate(tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs}')):
            data, target = data.to(device), target.to(device)
            
            optimizer.zero_grad()
            
            if use_amp and scaler is not None:
                # Mixed precision training
                with torch.cuda.amp.autocast():
                    output = model(data)
                    loss = criterion(output, target)
                
                scaler.scale(loss).backward()
                # Gradient clipping for stability
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                # Standard training
                output = model(data)
                loss = criterion(output, target)
                loss.backward()
                # Gradient clipping for stability
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            
            train_loss += loss.item()
            
            if batch_idx % 100 == 0:
                print(f'Batch {batch_idx}: Loss = {loss.item():.4f}')
        
        train_loss /= len(train_loader)
        train_losses.append(train_loss)
        
        # Validation
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                pred = output.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()
                total += target.size(0)
        
        accuracy = 100. * correct / total
        val_accuracies.append(accuracy)
        
        print(f'Epoch {epoch+1}: Train Loss = {train_loss:.4f}, Val Accuracy = {accuracy:.2f}%')
        
        # Early stopping logic
        if accuracy > best_val_acc:
            best_val_acc = accuracy
            patience_counter = 0
            # Save best model
            save_model_safely(model, device, 'vit_best_model.pth')
        else:
            patience_counter += 1
            
        if patience_counter >= patience:
            print(f'Early stopping at epoch {epoch+1} due to no improvement')
            break
            
        scheduler.step()
    
    return train_losses, val_accuracies

def plot_training_curves(train_losses, val_accuracies):
    """Plot training curves"""
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(train_losses)
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    
    plt.subplot(1, 2, 2)
    plt.plot(val_accuracies)
    plt.title('Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    
    plt.tight_layout()
    plt.savefig('training_curves.png', dpi=150, bbox_inches='tight')
    plt.close()  # Close figure to free memory

def setup_device_optimizations(device):
    """Setup device-specific optimizations"""
    if device.type == 'mps':
        # Apple Silicon optimizations
        torch.backends.mps.empty_cache()
        print("Apple Silicon MPS optimizations applied")
    elif device.type == 'cuda':
        # CUDA optimizations
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        print("CUDA optimizations applied")
    else:
        # CPU optimizations
        torch.set_num_threads(min(8, torch.get_num_threads()))
        print("CPU optimizations applied")

def save_model_safely(model, device, filename='vit_model.pth'):
    """Save model with device compatibility"""
    # Move model to CPU before saving to ensure compatibility
    model_cpu = model.cpu()
    torch.save(model_cpu.state_dict(), filename)
    # Move back to original device
    model.to(device)
    print(f"Model saved to {filename}")

def load_model_safely(model, device, filename='vit_model.pth'):
    """Load model with device compatibility"""
    try:
        state_dict = torch.load(filename, map_location='cpu')
        model.load_state_dict(state_dict)
        model.to(device)
        print(f"Model loaded from {filename}")
        return True
    except Exception as e:
        print(f"Failed to load model: {e}")
        return False

def main():
    """Main function to run the Vision Transformer analysis"""
    print("Vision Transformer Detailed Analysis")
    print("=" * 50)
    
    # Set device - optimized for Apple Silicon
    if torch.backends.mps.is_available():
        device = torch.device('mps')  # Apple Silicon GPU
        print("Using Apple Silicon GPU (MPS)")
    elif torch.cuda.is_available():
        device = torch.device('cuda')  # NVIDIA GPU
        print("Using NVIDIA GPU (CUDA)")
    else:
        device = torch.device('cpu')  # CPU fallback
        print("Using CPU")
    
    print(f"Device: {device}")
    
    # Apple Silicon MPS compatibility check
    if device.type == 'mps':
        print("Note: Apple Silicon MPS detected. Some operations may be slower than CUDA.")
        print("If you encounter issues, consider using CPU mode.")
    
    # Setup device-specific optimizations
    setup_device_optimizations(device)
    
    # Data preprocessing
    transform = transforms.Compose([
        transforms.Resize(32),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    # Load CIFAR-10 dataset
    print("Loading CIFAR-10 dataset...")
    train_dataset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    test_dataset = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    
    # Split test set into validation and test
    val_size = len(test_dataset) // 2
    test_size = len(test_dataset) - val_size
    val_dataset, test_dataset = torch.utils.data.random_split(test_dataset, [val_size, test_size])
    
    # Optimize batch size and num_workers for different devices
    if device.type == 'mps':
        batch_size = 32  # Smaller batch size for Apple Silicon
        num_workers = 0   # MPS doesn't support multiprocessing well
    elif device.type == 'cuda':
        batch_size = 64   # Larger batch size for CUDA
        num_workers = 2   # Multiple workers for CUDA
    else:
        batch_size = 32   # Moderate batch size for CPU
        num_workers = 2   # Multiple workers for CPU
    
    print(f"Using batch size: {batch_size}, num_workers: {num_workers}")
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    
    # Create model
    print("\nCreating Vision Transformer model...")
    model = VisionTransformer(
        img_size=32,
        patch_size=4,
        in_channels=3,
        num_classes=10,
        embed_dim=128,
        depth=6,
        num_heads=8,
        mlp_ratio=4,
        dropout=0.1
    ).to(device)
    
    # Print model summary
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Analyze model behavior before training
    print("\nAnalyzing model behavior...")
    analyze_model_behavior(model, val_loader, device)
    
    # Train the model
    print("\nTraining the model...")
    try:
        train_losses, val_accuracies = train_model(model, train_loader, val_loader, device, num_epochs=5)
    except RuntimeError as e:
        if "out of memory" in str(e).lower() or "mps" in str(e).lower():
            print(f"Training failed: {e}")
            print("This might be due to Apple Silicon MPS limitations.")
            print("Trying with CPU instead...")
            device = torch.device('cpu')
            model = model.to(device)
            setup_device_optimizations(device)
            train_losses, val_accuracies = train_model(model, train_loader, val_loader, device, num_epochs=5)
        else:
            raise e
    
    # Plot training curves
    plot_training_curves(train_losses, val_accuracies)
    
    # Save the trained model
    save_model_safely(model, device, 'vit_cifar10_trained.pth')
    
    # Final evaluation
    print("\nFinal evaluation...")
    model.eval()
    correct = 0
    total = 0
    
    try:
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                pred = output.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()
                total += target.size(0)
        
        final_accuracy = 100. * correct / total
        print(f"Final Test Accuracy: {final_accuracy:.2f}%")
        
    except RuntimeError as e:
        if "out of memory" in str(e).lower() or "mps" in str(e).lower():
            print(f"Evaluation failed: {e}")
            print("Trying with smaller batch size...")
            # Create a smaller test loader
            small_test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=0)
            
            correct = 0
            total = 0
            with torch.no_grad():
                for data, target in small_test_loader:
                    data, target = data.to(device), target.to(device)
                    output = model(data)
                    pred = output.argmax(dim=1, keepdim=True)
                    correct += pred.eq(target.view_as(pred)).sum().item()
                    total += target.size(0)
            
            final_accuracy = 100. * correct / total
            print(f"Final Test Accuracy (small batch): {final_accuracy:.2f}%")
        else:
            raise e
    
    # Analyze attention patterns after training
    print("\nAnalyzing attention patterns after training...")
    analyze_model_behavior(model, test_loader, device)
    
    # Print final summary
    print("\n" + "="*50)
    print("TRAINING SUMMARY")
    print("="*50)
    print(f"Device used: {device}")
    print(f"Final test accuracy: {final_accuracy:.2f}%")
    print(f"Model saved as: vit_cifar10_trained.pth")
    print(f"Best model saved as: vit_best_model.pth")
    print(f"Visualizations saved as PNG files")
    print("="*50)
    print("\nVision Transformer analysis complete!")
    
    # Clean up device memory
    if device.type == 'mps':
        torch.backends.mps.empty_cache()
    elif device.type == 'cuda':
        torch.cuda.empty_cache()

if __name__ == "__main__":
    main() 