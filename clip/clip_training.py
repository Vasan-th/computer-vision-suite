import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
import json
from tqdm import tqdm
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict, Optional
import random
from pathlib import Path

# Set random seeds for reproducibility
torch.manual_seed(42)
random.seed(42)
np.random.seed(42)

class CLIPDataset(Dataset):
    """Custom dataset for CLIP training with image-text pairs."""
    
    def __init__(self, data_dir: str, transform=None, max_length: int = 77):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.max_length = max_length
        
        # Sample dataset structure - modify based on your actual data
        self.samples = self._create_sample_data()
        
    def _create_sample_data(self) -> List[Dict]:
        """Create sample image-text pairs for demonstration."""
        # This is a sample structure - replace with your actual data loading logic
        samples = [
            {"image": "sample_images/cat.jpg", "text": "a cute cat sitting"},
            {"image": "sample_images/dog.jpg", "text": "a friendly dog running"},
            {"image": "sample_images/car.jpg", "text": "a red sports car"},
            {"image": "sample_images/house.jpg", "text": "a beautiful house"},
            {"image": "sample_images/tree.jpg", "text": "a tall green tree"},
        ]
        return samples
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Load image (create dummy image if file doesn't exist)
        try:
            image_path = self.data_dir / sample["image"]
            if image_path.exists():
                image = Image.open(image_path).convert('RGB')
            else:
                # Create dummy image for demonstration
                image = Image.new('RGB', (224, 224), color=(random.randint(0, 255), 
                                                           random.randint(0, 255), 
                                                           random.randint(0, 255)))
        except:
            image = Image.new('RGB', (224, 224), color=(128, 128, 128))
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        # Simple text tokenization (replace with proper tokenizer in production)
        text = sample["text"]
        text_tokens = self._simple_tokenize(text)
        
        return {
            'image': image,
            'text': text,
            'text_tokens': text_tokens
        }
    
    def _simple_tokenize(self, text: str) -> torch.Tensor:
        """Simple tokenization for demonstration. Use proper tokenizer in production."""
        # Convert text to lowercase and split into words
        words = text.lower().split()
        
        # Create simple vocabulary mapping
        vocab = {"<pad>": 0, "<unk>": 1, "<sos>": 2, "<eos>": 3}
        for word in words:
            if word not in vocab:
                vocab[word] = len(vocab)
        
        # Tokenize
        tokens = [vocab.get(word, vocab["<unk>"]) for word in words]
        tokens = [vocab["<sos>"]] + tokens + [vocab["<eos>"]]
        
        # Pad or truncate to max_length
        if len(tokens) < self.max_length:
            tokens.extend([vocab["<pad>"]] * (self.max_length - len(tokens)))
        else:
            tokens = tokens[:self.max_length]
        
        return torch.tensor(tokens, dtype=torch.long)

class ImageEncoder(nn.Module):
    """Simple CNN-based image encoder for CLIP."""
    
    def __init__(self, embed_dim: int = 512):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, embed_dim)
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv3(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv4(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        x = self.dropout(x)
        return x

class TextEncoder(nn.Module):
    """Simple transformer-based text encoder for CLIP."""
    
    def __init__(self, vocab_size: int = 1000, embed_dim: int = 512, max_length: int = 77):
        super().__init__()
        self.embed_dim = embed_dim
        self.max_length = max_length
        
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.pos_encoding = nn.Parameter(torch.randn(1, max_length, embed_dim))
        
        # Simple transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, 
            nhead=8, 
            dim_feedforward=2048,
            dropout=0.1,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=6)
        
        self.fc = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, x):
        # x shape: (batch_size, seq_len)
        x = self.embedding(x) * (self.embed_dim ** 0.5)
        x = x + self.pos_encoding[:, :x.size(1), :]
        x = self.transformer(x)
        
        # Global average pooling
        x = x.mean(dim=1)
        x = self.fc(x)
        x = self.dropout(x)
        return x

class CLIPModel(nn.Module):
    """CLIP model combining image and text encoders."""
    
    def __init__(self, embed_dim: int = 512, vocab_size: int = 1000, max_length: int = 77):
        super().__init__()
        self.image_encoder = ImageEncoder(embed_dim)
        self.text_encoder = TextEncoder(vocab_size, embed_dim, max_length)
        
        # Projection layers
        self.image_projection = nn.Linear(embed_dim, embed_dim)
        self.text_projection = nn.Linear(embed_dim, embed_dim)
        
        # Temperature parameter
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        
    def encode_image(self, image):
        return self.image_projection(self.image_encoder(image))
    
    def encode_text(self, text):
        return self.text_projection(self.text_encoder(text))
    
    def forward(self, image, text):
        image_features = self.encode_image(image)
        text_features = self.encode_text(text)
        
        # Normalize features
        image_features = F.normalize(image_features, dim=-1)
        text_features = F.normalize(text_features, dim=-1)
        
        # Compute logits
        logit_scale = self.logit_scale.exp()
        logits_per_image = logit_scale * image_features @ text_features.T
        logits_per_text = logits_per_image.T
        
        return logits_per_image, logits_per_text

def contrastive_loss(logits_per_image, logits_per_text):
    """Compute contrastive loss for CLIP training."""
    labels = torch.arange(logits_per_image.size(0), device=logits_per_image.device)
    loss_i = F.cross_entropy(logits_per_image, labels)
    loss_t = F.cross_entropy(logits_per_text, labels)
    return (loss_i + loss_t) / 2

def train_clip(model, train_loader, optimizer, device, num_epochs=10):
    """Training loop for CLIP model."""
    model.train()
    losses = []
    
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        progress_bar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs}')
        
        for batch in progress_bar:
            images = batch['image'].to(device)
            text_tokens = batch['text_tokens'].to(device)
            
            optimizer.zero_grad()
            
            logits_per_image, logits_per_text = model(images, text_tokens)
            loss = contrastive_loss(logits_per_image, logits_per_text)
            
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_loss = epoch_loss / len(train_loader)
        losses.append(avg_loss)
        print(f'Epoch {epoch+1}/{num_epochs}, Average Loss: {avg_loss:.4f}')
    
    return losses

def evaluate_clip(model, test_loader, device):
    """Evaluate CLIP model performance."""
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch in test_loader:
            images = batch['image'].to(device)
            text_tokens = batch['text_tokens'].to(device)
            
            logits_per_image, logits_per_text = model(images, text_tokens)
            
            # Compute accuracy
            pred = logits_per_image.argmax(dim=1)
            labels = torch.arange(images.size(0), device=device)
            correct += (pred == labels).sum().item()
            total += images.size(0)
    
    accuracy = correct / total
    print(f'Test Accuracy: {accuracy:.4f}')
    return accuracy

def plot_training_loss(losses):
    """Plot training loss over epochs."""
    plt.figure(figsize=(10, 6))
    plt.plot(losses, 'b-', linewidth=2)
    plt.title('CLIP Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('clip_training_loss.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """Main training function."""
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Hyperparameters
    embed_dim = 512
    vocab_size = 1000
    max_length = 77
    batch_size = 8
    learning_rate = 1e-4
    num_epochs = 10
    
    # Data transforms
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    # Create datasets
    train_dataset = CLIPDataset('sample_data', transform=transform, max_length=max_length)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    # Create model
    model = CLIPModel(embed_dim=embed_dim, vocab_size=vocab_size, max_length=max_length).to(device)
    
    # Print model summary
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Total parameters: {total_params:,}')
    print(f'Trainable parameters: {trainable_params:,}')
    
    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    
    # Training
    print("Starting CLIP training...")
    losses = train_clip(model, train_loader, optimizer, device, num_epochs)
    
    # Evaluation
    print("Evaluating model...")
    accuracy = evaluate_clip(model, train_loader, device)  # Using train_loader as test for demo
    
    # Plot results
    plot_training_loss(losses)
    
    # Save model
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'losses': losses,
        'accuracy': accuracy,
        'config': {
            'embed_dim': embed_dim,
            'vocab_size': vocab_size,
            'max_length': max_length
        }
    }, 'clip_model_checkpoint.pth')
    
    print("Training completed! Model saved to 'clip_model_checkpoint.pth'")
    print(f"Final accuracy: {accuracy:.4f}")

if __name__ == "__main__":
    main()