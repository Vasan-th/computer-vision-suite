import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

class VariationalAutoencoder(nn.Module):
    """
    Variational Autoencoder (VAE): Probabilistic version of autoencoder
    - Learns a distribution over latent space instead of point estimates
    - Enables generation of new data by sampling from latent space
    - Uses reparameterization trick for backpropagation
    """
    
    def __init__(self, input_dim=784, hidden_dim=512, latent_dim=128):
        super(VariationalAutoencoder, self).__init__()
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU()
        )
        
        # Latent space parameters
        self.fc_mu = nn.Linear(hidden_dim // 2, latent_dim)
        self.fc_var = nn.Linear(hidden_dim // 2, latent_dim)
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
            nn.Sigmoid()
        )
    
    def encode(self, x):
        """Encode input to latent parameters"""
        h = self.encoder(x)
        mu = self.fc_mu(h)
        log_var = self.fc_var(h)
        return mu, log_var
    
    def reparameterize(self, mu, log_var):
        """Reparameterization trick: sample from N(mu, var)"""
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        """Decode latent representation"""
        return self.decoder(z)
    
    def forward(self, x):
        # Flatten input
        batch_size = x.size(0)
        x = x.view(batch_size, -1)
        
        # Encode
        mu, log_var = self.encode(x)
        
        # Reparameterize
        z = self.reparameterize(mu, log_var)
        
        # Decode
        reconstructed = self.decoder(z)
        
        return reconstructed, mu, log_var

def vae_loss(reconstructed, original, mu, log_var, beta=1.0):
    """
    VAE Loss: Reconstruction Loss + KL Divergence
    - Reconstruction Loss: How well we can reconstruct the input
    - KL Divergence: How close the latent distribution is to N(0,1)
    """
    
    # Reconstruction Loss (Binary Cross Entropy for binary data)
    recon_loss = F.binary_cross_entropy(reconstructed, original.view(original.size(0), -1), reduction='sum')
    
    # KL Divergence: KL(N(mu, var) || N(0,1))
    kl_loss = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
    
    # Total loss
    total_loss = recon_loss + beta * kl_loss
    
    return total_loss, recon_loss, kl_loss

def train_vae(model, train_loader, val_loader, num_epochs=50, lr=0.001, beta=1.0):
    """Training function for VAE"""
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    train_losses = []
    val_losses = []
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        train_loss = 0.0
        train_recon_loss = 0.0
        train_kl_loss = 0.0
        
        for batch_idx, (data, _) in enumerate(train_loader):
            data = data.to(device)
            
            optimizer.zero_grad()
            reconstructed, mu, log_var = model(data)
            
            loss, recon_loss, kl_loss = vae_loss(reconstructed, data, mu, log_var, beta)
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            train_recon_loss += recon_loss.item()
            train_kl_loss += kl_loss.item()
        
        train_loss /= len(train_loader)
        train_recon_loss /= len(train_loader)
        train_kl_loss /= len(train_loader)
        train_losses.append(train_loss)
        
        # Validation
        model.eval()
        val_loss = 0.0
        
        with torch.no_grad():
            for data, _ in val_loader:
                data = data.to(device)
                reconstructed, mu, log_var = model(data)
                loss, _, _ = vae_loss(reconstructed, data, mu, log_var, beta)
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        val_losses.append(val_loss)
        
        if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}]')
            print(f'  Train Loss: {train_loss:.2f} (Recon: {train_recon_loss:.2f}, KL: {train_kl_loss:.2f})')
            print(f'  Val Loss: {val_loss:.2f}')
    
    return train_losses, val_losses

def generate_samples(model, num_samples=16):
    """Generate new samples from VAE"""
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.eval()
    
    with torch.no_grad():
        # Sample from N(0,1)
        z = torch.randn(num_samples, model.fc_mu.out_features).to(device)
        
        # Decode
        generated = model.decode(z)
        generated = generated.view(num_samples, 28, 28)
    
    return generated

def visualize_vae_results(model, test_loader, num_samples=8):
    """Visualize VAE results"""
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.eval()
    
    # Get sample data
    data_iter = iter(test_loader)
    images, _ = next(data_iter)
    images = images[:num_samples].to(device)
    
    # Reconstruct
    with torch.no_grad():
        reconstructed, mu, log_var = model(images)
        reconstructed = reconstructed.view(num_samples, 28, 28)
    
    # Generate new samples
    generated = generate_samples(model, num_samples)
    
    # Plot
    fig, axes = plt.subplots(3, num_samples, figsize=(2*num_samples, 6))
    
    for i in range(num_samples):
        # Original
        axes[0, i].imshow(images[i].cpu().squeeze(), cmap='gray')
        axes[0, i].set_title(f'Original {i+1}')
        axes[0, i].axis('off')
        
        # Reconstructed
        axes[1, i].imshow(reconstructed[i].cpu(), cmap='gray')
        axes[1, i].set_title(f'Reconstructed {i+1}')
        axes[1, i].axis('off')
        
        # Generated
        axes[2, i].imshow(generated[i].cpu(), cmap='gray')
        axes[2, i].set_title(f'Generated {i+1}')
        axes[2, i].axis('off')
    
    plt.tight_layout()
    plt.show()

def main():
    """Main function to demonstrate VAE"""
    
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
    model = VariationalAutoencoder(input_dim=784, hidden_dim=512, latent_dim=128)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Train model
    print("Training Variational Autoencoder...")
    train_losses, val_losses = train_vae(model, train_loader, val_loader, num_epochs=30)
    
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
    visualize_vae_results(model, test_loader)
    
    plt.tight_layout()
    plt.show()
    
    # Save model
    torch.save(model.state_dict(), 'vae.pth')
    print("Model saved as 'vae.pth'")

if __name__ == "__main__":
    main()



























































































































