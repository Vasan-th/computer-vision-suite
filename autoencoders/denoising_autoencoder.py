import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

class DenoisingAutoencoder(nn.Module):
    """
    Denoising Autoencoder: Learns to reconstruct clean data from noisy input
    - Useful for data cleaning and noise removal
    - Improves robustness of learned representations
    """
    
    def __init__(self, input_dim=784, hidden_dim=256, latent_dim=64):
        super(DenoisingAutoencoder, self).__init__()
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),  # Add dropout for regularization
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim // 2, latent_dim)
        )
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, input_dim),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        # Flatten input
        batch_size = x.size(0)
        x = x.view(batch_size, -1)
        
        # Encode
        latent = self.encoder(x)
        
        # Decode
        reconstructed = self.decoder(latent)
        
        return reconstructed, latent
    
    def encode(self, x):
        batch_size = x.size(0)
        x = x.view(batch_size, -1)
        return self.encoder(x)
    
    def decode(self, latent):
        return self.decoder(latent)

def add_noise(images, noise_factor=0.3):
    """Add random noise to images"""
    noisy_images = images + noise_factor * torch.randn_like(images)
    noisy_images = torch.clamp(noisy_images, 0, 1)  # Clamp to [0,1]
    return noisy_images

def train_denoising_autoencoder(model, train_loader, val_loader, num_epochs=50, lr=0.001, noise_factor=0.3):
    """Training function for denoising autoencoder"""
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    train_losses = []
    val_losses = []
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        train_loss = 0.0
        
        for batch_idx, (data, _) in enumerate(train_loader):
            data = data.to(device)
            
            # Add noise to input
            noisy_data = add_noise(data, noise_factor)
            
            optimizer.zero_grad()
            reconstructed, _ = model(noisy_data)
            loss = criterion(reconstructed, data.view(data.size(0), -1))
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        train_losses.append(train_loss)
        
        # Validation
        model.eval()
        val_loss = 0.0
        
        with torch.no_grad():
            for data, _ in val_loader:
                data = data.to(device)
                noisy_data = add_noise(data, noise_factor)
                reconstructed, _ = model(noisy_data)
                loss = criterion(reconstructed, data.view(data.size(0), -1))
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        val_losses.append(val_loss)
        
        if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}')
    
    return train_losses, val_losses

def visualize_denoising_results(model, test_loader, num_samples=8, noise_factor=0.3):
    """Visualize denoising results"""
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.eval()
    
    # Get sample data
    data_iter = iter(test_loader)
    images, _ = next(data_iter)
    images = images[:num_samples].to(device)
    
    # Add noise
    noisy_images = add_noise(images, noise_factor)
    
    # Reconstruct
    with torch.no_grad():
        reconstructed, _ = model(noisy_images)
        reconstructed = reconstructed.view(num_samples, 28, 28)
    
    # Plot
    fig, axes = plt.subplots(3, num_samples, figsize=(2*num_samples, 6))
    
    for i in range(num_samples):
        # Original
        axes[0, i].imshow(images[i].cpu().squeeze(), cmap='gray')
        axes[0, i].set_title(f'Original {i+1}')
        axes[0, i].axis('off')
        
        # Noisy
        axes[1, i].imshow(noisy_images[i].cpu().squeeze(), cmap='gray')
        axes[1, i].set_title(f'Noisy {i+1}')
        axes[1, i].axis('off')
        
        # Denoised
        axes[2, i].imshow(reconstructed[i].cpu(), cmap='gray')
        axes[2, i].set_title(f'Denoised {i+1}')
        axes[2, i].axis('off')
    
    plt.tight_layout()
    plt.show()

def main():
    """Main function to demonstrate denoising autoencoder"""
    
    # Data loading
    transform = transforms.Compose([
        transforms.ToTensor()
    ])
    
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST('./data', train=False, transform=transform)
    
    # Split training data
    train_size = int(0.8 * len(train_dataset))
    val_size = len(train_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(train_dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)
    
    # Create model
    model = DenoisingAutoencoder(input_dim=784, hidden_dim=256, latent_dim=64)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Train model
    print("Training Denoising Autoencoder...")
    train_losses, val_losses = train_denoising_autoencoder(
        model, train_loader, val_loader, num_epochs=30, noise_factor=0.3
    )
    
    # Plot training curves
    plt.figure(figsize=(10, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Training Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    # Visualize results
    plt.subplot(1, 2, 2)
    visualize_denoising_results(model, test_loader, noise_factor=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Save model
    torch.save(model.state_dict(), 'denoising_autoencoder.pth')
    print("Model saved as 'denoising_autoencoder.pth'")

if __name__ == "__main__":
    main()



























































































































