#!/usr/bin/env python3
"""
Convolutional Neural Network (CNN) Implementation and Analysis
============================================================

This script provides a detailed understanding of CNNs by:
1. Implementing multiple CNN architectures from scratch
2. Breaking down each component (convolutional layers, pooling, fully connected)
3. Visualizing feature maps and activation patterns
4. Training on CIFAR-10 dataset
5. Analyzing the model's behavior step-by-step

Author: CNN Analysis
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

# Set matplotlib backend for interactive display
plt.ion()  # Turn on interactive mode for real-time plotting

class ConvBlock(nn.Module):
    """
    Convolutional Block
    
    This consists of:
    1. Convolutional layer
    2. Batch normalization
    3. ReLU activation
    4. Optional dropout
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, dropout=0.1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        # Although we are using inplace operation with ReLU, pytorch handles this for autograd by creating a view/copy when necessary for gradient computation
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        
    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.dropout(x)
        return x

class ResidualBlock(nn.Module):
    """
    Residual Block for ResNet-style architectures
    
    Implements skip connections to help with gradient flow in deep networks
    """
    def __init__(self, in_channels, out_channels, stride=1, dropout=0.1):
        super().__init__()
        self.conv1 = ConvBlock(in_channels, out_channels, stride=stride, dropout=dropout)
        self.conv2 = ConvBlock(out_channels, out_channels, dropout=0)  # No dropout after second conv
        
        # Skip connection
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
    
    def forward(self, x):
        residual = self.shortcut(x)
        out = self.conv1(x)
        out = self.conv2(out)
        out += residual
        return F.relu(out)

class SimpleCNN(nn.Module):
    """
    Simple CNN Architecture
    
    A basic CNN with:
    1. Convolutional layers with increasing filter sizes
    2. Max pooling for downsampling
    3. Fully connected layers for classification
    """
    def __init__(self, num_classes=10, dropout=0.1):
        super().__init__()
        
        # Feature extraction layers
        self.features = nn.Sequential(
            ConvBlock(3, 32, dropout=dropout),      # 32x32 -> 32x32
            ConvBlock(32, 32, dropout=dropout),     # 32x32 -> 32x32
            nn.MaxPool2d(2, 2),                     # 32x32 -> 16x16
            
            ConvBlock(32, 64, dropout=dropout),     # 16x16 -> 16x16
            ConvBlock(64, 64, dropout=dropout),     # 16x16 -> 16x16
            nn.MaxPool2d(2, 2),                     # 16x16 -> 8x8
            
            ConvBlock(64, 128, dropout=dropout),    # 8x8 -> 8x8
            ConvBlock(128, 128, dropout=dropout),   # 8x8 -> 8x8
            nn.MaxPool2d(2, 2),                     # 8x8 -> 4x4
        )
        
        # Global average pooling and classification
        # AdaptiveAvgPool2d is a pooling layer that automatically adapts to the input size (H, W), so that the output size is always of whatever provided (here it is 1x1)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(128, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )
        
        # Initialize weights
        # nn.Module.apply is a method that applies a function to all submodules of the module.
        self.apply(self._init_weights)
    
    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0, 0.01)
            nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

class ResNetStyleCNN(nn.Module):
    """
    ResNet-style CNN with residual connections
    
    A deeper CNN that uses residual connections to maintain gradient flow
    """
    def __init__(self, num_classes=10, dropout=0.1):
        super().__init__()
        
        # Initial convolution
        self.conv1 = ConvBlock(3, 64, kernel_size=3, stride=1, padding=1, dropout=0)
        
        # Residual blocks
        self.layer1 = self._make_layer(64, 64, 2, stride=1, dropout=dropout)    # 32x32
        self.layer2 = self._make_layer(64, 128, 2, stride=2, dropout=dropout)   # 16x16
        self.layer3 = self._make_layer(128, 256, 2, stride=2, dropout=dropout)  # 8x8
        
        # Global average pooling and classification
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(256, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )
        
        # Initialize weights
        self.apply(self._init_weights) # operates on each layer in the model during initialization
    
    def _make_layer(self, in_channels, out_channels, blocks, stride, dropout):
        layers = []
        layers.append(ResidualBlock(in_channels, out_channels, stride, dropout))
        for _ in range(1, blocks):
            layers.append(ResidualBlock(out_channels, out_channels, 1, dropout))
        return nn.Sequential(*layers)
    
    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0, 0.01)
            nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

class DenseNetStyleCNN(nn.Module):
    """
    DenseNet-style CNN with dense connections
    
    A CNN that connects each layer to every other layer in a feed-forward fashion
    """
    def __init__(self, num_classes=10, dropout=0.1):
        super().__init__()
        
        # Initial convolution
        self.conv1 = ConvBlock(3, 64, dropout=0)
        
        # Dense blocks
        self.dense1 = self._make_dense_block(64, 4, dropout)      # 32x32
        self.trans1 = self._make_transition(64 + 4*32, 128)       # 32x32 -> 16x16
        
        self.dense2 = self._make_dense_block(128, 4, dropout)     # 16x16
        self.trans2 = self._make_transition(128 + 4*32, 256)      # 16x16 -> 8x8
        
        self.dense3 = self._make_dense_block(256, 4, dropout)     # 8x8
        
        # Global average pooling and classification
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(256 + 4*32, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _make_dense_block(self, in_channels, num_layers, dropout):
        layers = []
        for i in range(num_layers):
            out_channels = 32
            layers.append(ConvBlock(in_channels + i * out_channels, out_channels, dropout=dropout))
        return nn.Sequential(*layers)
    
    def _make_transition(self, in_channels, out_channels):
        # trans layers are used in b/w dense blocks to downsample the channel count, as it gets too large to handle over-depth with dense blocks
        return nn.Sequential(
            # Reduce the channel count 
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            # Reduce the spatial dimensions (H, W)
            nn.AvgPool2d(2, 2)
        )
    
    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0, 0.01)
            nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        x = self.conv1(x)
        
        # Dense block 1
        dense1_out = [x]
        for layer in self.dense1:
            dense1_out.append(layer(torch.cat(dense1_out, 1)))
        x = torch.cat(dense1_out, 1)
        x = self.trans1(x)
        
        # Dense block 2
        dense2_out = [x]
        for layer in self.dense2:
            dense2_out.append(layer(torch.cat(dense2_out, 1)))
        x = torch.cat(dense2_out, 1)
        x = self.trans2(x)
        
        # Dense block 3
        dense3_out = [x]
        for layer in self.dense3:
            dense3_out.append(layer(torch.cat(dense3_out, 1)))
        x = torch.cat(dense3_out, 1)
        
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

def visualize_feature_maps(model, image, layer_name, save_path=None):
    """Visualize feature maps from a specific layer"""
    model.eval()
    
    # Register hook to capture feature maps
    feature_maps = {}
    def hook_fn(name):
        def hook(module, input, output):
            feature_maps[name] = output.detach()
        return hook
    
    # Register hooks for different layer types
    hooks = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            hooks.append(module.register_forward_hook(hook_fn(name)))
    
    # Forward pass
    with torch.no_grad():
        _ = model(image.unsqueeze(0))
    
    # Remove hooks
    for hook in hooks:
        hook.remove()
    
    # Visualize feature maps
    if feature_maps:
        # Get the first convolutional layer's feature maps
        first_conv_name = list(feature_maps.keys())[0]
        maps = feature_maps[first_conv_name][0]  # First batch
        
        # Create visualization
        n_maps = min(16, maps.shape[0])  # Show first 16 feature maps
        fig, axes = plt.subplots(4, 4, figsize=(12, 12))
        
        for i in range(n_maps):
            row, col = i // 4, i % 4
            axes[row, col].imshow(maps[i].cpu(), cmap='viridis')
            axes[row, col].set_title(f'Feature Map {i}')
            axes[row, col].axis('off')
        
        plt.tight_layout()
        plt.show()  # Display the plot instead of saving
        plt.pause(0.1)  # Brief pause to ensure plot is displayed
        
        print(f"Feature maps displayed")
    else:
        print("No feature maps captured")

def visualize_activation_patterns(model, image, save_path=None):
    """Visualize activation patterns across different layers"""
    model.eval()
    
    activations = {}
    def hook_fn(name):
        def hook(module, input, output):
            activations[name] = output.detach()
        return hook
    
    # Register hooks for different layer types
    hooks = []
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.ReLU, nn.MaxPool2d)):
            hooks.append(module.register_forward_hook(hook_fn(name)))
    
    # Forward pass
    with torch.no_grad():
        _ = model(image.unsqueeze(0))
    
    # Remove hooks
    for hook in hooks:
        hook.remove()
    
    # Visualize activations
    if activations:
        # Select a few key layers
        key_layers = ['conv1', 'features.1', 'features.4', 'features.7']
        available_layers = [name for name in key_layers if name in activations]
        
        if available_layers:
            fig, axes = plt.subplots(2, len(available_layers), figsize=(4*len(available_layers), 8))
            
            for i, layer_name in enumerate(available_layers):
                act = activations[layer_name][0]  # First batch
                
                # Show first channel
                axes[0, i].imshow(act[0].cpu(), cmap='viridis')
                axes[0, i].set_title(f'{layer_name} - Channel 0')
                axes[0, i].axis('off')
                
                # Show average across channels
                avg_act = act.mean(dim=0).cpu()
                axes[1, i].imshow(avg_act, cmap='viridis')
                axes[1, i].set_title(f'{layer_name} - Average')
                axes[1, i].axis('off')
            
            plt.tight_layout()
            plt.show()  # Display the plot instead of saving
            plt.pause(0.1)  # Brief pause to ensure plot is displayed
            
            print(f"Activation patterns displayed")

def analyze_model_behavior(model, dataloader, device):
    """Analyze how the CNN processes images step by step"""
    model.eval()
    
    with torch.no_grad():
        # Get a batch of images
        images, labels = next(iter(dataloader))
        images = images.to(device)
        
        # Forward pass
        output = model(images)
        
        # Analyze output
        print(f"Model output shape: {output.shape}")
        print(f"Number of classes: {output.shape[1]}")
        
        # Analyze feature extraction
        if hasattr(model, 'features'):
            # For models with a features module
            features = model.features(images)
            print(f"Feature extraction output shape: {features.shape}")
        
        # Show feature map visualization for first image
        visualize_feature_maps(model, images[0], 'conv1')
        visualize_activation_patterns(model, images[0])

def train_model(model, train_loader, val_loader, device, num_epochs=10):
    """Train the CNN"""
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    # Cosine scheduler without restart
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
    patience = 5
    patience_counter = 0
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        train_loss = 0
        for batch_idx, (data, target) in enumerate(tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs}')):
            data, target = data.to(device), target.to(device)
            
            # zero-out gradients of previous step/batch
            optimizer.zero_grad()
            
            if use_amp and scaler is not None:
                # Mixed precision training
                with torch.cuda.amp.autocast():
                    output = model(data)
                    loss = criterion(output, target)
                
                scaler.scale(loss).backward()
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
            save_model_safely(model, device, 'cnn_best_model.pth')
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
    plt.show()  # Display the plot instead of saving
    plt.pause(0.1)  # Brief pause to ensure plot is displayed

def setup_device_optimizations(device):
    """Setup device-specific optimizations"""
    if device.type == 'mps':
        # Apple Silicon optimizations
        torch.backends.mps.empty_cache()
        print("Apple Silicon MPS optimizations applied")
    elif device.type == 'cuda':
        # CUDA optimizations
        # benchmark: enables cudnn to find the best algorithm for the given problem & configuration
        torch.backends.cudnn.benchmark = True
        # deterministic: ensures the same results are obtained for the same input in the same order but slower; vice versa for benchmark
        torch.backends.cudnn.deterministic = False
        print("CUDA optimizations applied")
    else:
        # CPU optimizations
        torch.set_num_threads(min(8, torch.get_num_threads()))
        print("CPU optimizations applied")

def save_model_safely(model, device, filename='cnn_model.pth'):
    """Save model with device compatibility"""
    # Move model to CPU before saving to ensure compatibility
    model_cpu = model.cpu()
    torch.save(model_cpu.state_dict(), filename)
    # Move back to original device
    model.to(device)
    print(f"Model saved to {filename}")

def load_model_safely(model, device, filename='cnn_model.pth'):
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
    """Main function to run the CNN analysis"""
    print("CNN Detailed Analysis")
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
    
    # Create different CNN models
    print("\nCreating CNN models...")
    
    models = {
        'SimpleCNN': SimpleCNN(num_classes=10, dropout=0.1),
        'ResNetStyleCNN': ResNetStyleCNN(num_classes=10, dropout=0.1),
        'DenseNetStyleCNN': DenseNetStyleCNN(num_classes=10, dropout=0.1)
    }
    
    # Train each model
    results = {}
    
    for model_name, model in models.items():
        print(f"\n{'='*20} Training {model_name} {'='*20}")
        
        model = model.to(device)
        
        # Print model summary
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"{model_name} - Total parameters: {total_params:,}")
        print(f"{model_name} - Trainable parameters: {trainable_params:,}")
        
        # Analyze model behavior before training
        print(f"\nAnalyzing {model_name} behavior...")
        try:
            analyze_model_behavior(model, val_loader, device)
        except Exception as e:
            print(f"Analysis failed for {model_name}: {e}")
        
        # Train the model
        print(f"\nTraining {model_name}...")
        try:
            train_losses, val_accuracies = train_model(model, train_loader, val_loader, device, num_epochs=10)
            results[model_name] = {
                'train_losses': train_losses,
                'val_accuracies': val_accuracies,
                'model': model
            }
            
            # Plot training curves
            plot_training_curves(train_losses, val_accuracies)
            
            # Save the trained model
            save_model_safely(model, device, f'{model_name.lower()}_cifar10_trained.pth')
            
        except RuntimeError as e:
            if "out of memory" in str(e).lower() or "mps" in str(e).lower():
                print(f"Training failed for {model_name}: {e}")
                print("This might be due to Apple Silicon MPS limitations.")
                print("Trying with CPU instead...")
                device = torch.device('cpu')
                model = model.to(device)
                setup_device_optimizations(device)
                train_losses, val_accuracies = train_model(model, train_loader, val_loader, device, num_epochs=10)
                results[model_name] = {
                    'train_losses': train_losses,
                    'val_accuracies': val_accuracies,
                    'model': model
                }
            else:
                print(f"Training failed for {model_name}: {e}")
                continue
    
    # Compare models
    if results:
        print("\n" + "="*50)
        print("MODEL COMPARISON")
        print("="*50)
        
        for model_name, result in results.items():
            final_val_acc = result['val_accuracies'][-1] if result['val_accuracies'] else 0
            print(f"{model_name}: Final Validation Accuracy = {final_val_acc:.2f}%")
        
        # Find best model
        best_model_name = max(results.keys(), key=lambda x: results[x]['val_accuracies'][-1] if results[x]['val_accuracies'] else 0)
        best_model = results[best_model_name]['model']
        
        print(f"\nBest performing model: {best_model_name}")
        
        # Final evaluation with best model
        print("\nFinal evaluation with best model...")
        best_model.eval()
        correct = 0
        total = 0
        
        try:
            with torch.no_grad():
                for data, target in test_loader:
                    data, target = data.to(device), target.to(device)
                    output = best_model(data)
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
                        output = best_model(data)
                        pred = output.argmax(dim=1, keepdim=True)
                        correct += pred.eq(target.view_as(pred)).sum().item()
                        total += target.size(0)
                
                final_accuracy = 100. * correct / total
                print(f"Final Test Accuracy (small batch): {final_accuracy:.2f}%")
            else:
                raise e
        
        # Analyze attention patterns after training
        print("\nAnalyzing best model behavior after training...")
        try:
            analyze_model_behavior(best_model, test_loader, device)
        except Exception as e:
            print(f"Final analysis failed: {e}")
        
        # Print final summary
        print("\n" + "="*50)
        print("TRAINING SUMMARY")
        print("="*50)
        print(f"Device used: {device}")
        print(f"Best model: {best_model_name}")
        print(f"Final test accuracy: {final_accuracy:.2f}%")
        print(f"Models saved with prefix: [modelname]_cifar10_trained.pth")
        print(f"Best model saved as: cnn_best_model.pth")
        print(f"Visualizations displayed as interactive plots")
        print("="*50)
        print("\nCNN analysis complete!")
        
        # Clean up device memory
        if device.type == 'mps':
            torch.backends.mps.empty_cache()
        elif device.type == 'cuda':
            torch.cuda.empty_cache()
    else:
        print("No models were successfully trained.")

if __name__ == "__main__":
    main() 