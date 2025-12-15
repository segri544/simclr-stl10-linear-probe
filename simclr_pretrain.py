import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from model import SimCLR
from data_utils import get_dataloaders
from config import DEVICE, SSL_EPOCHS, SSL_LR, TEMP, SSL_BATCH_SIZE

# --- The Crucial NT-Xent Loss Function ---
# Note: This is a simplified implementation for clarity.
class NTXentLoss(nn.Module):
    def __init__(self, temperature, device):
        super().__init__()
        self.temperature = temperature
        self.device = device
        self.criterion = nn.CrossEntropyLoss(reduction="sum")

    def forward(self, z_i, z_j):
        """
        Calculates the NT-Xent loss for a batch of positive pairs (z_i, z_j).
        z_i, z_j are BxD tensors (B=Batch Size, D=Projection Dim)
        """
        # Concatenate all embeddings to form a 2B x D tensor
        z = torch.cat([z_i, z_j], dim=0)
        
        # 1. Compute cosine similarity (sim(z_i, z_j) = z_i @ z_j.T)
        # 2B x 2B matrix where entry (i, j) is sim(z_i, z_j)
        similarity_matrix = F.cosine_similarity(z.unsqueeze(1), z.unsqueeze(0), dim=2)

        # 2. Setup the labels/masks: Positive pairs are (i, i+B) and (i+B, i)
        # Create mask for positive pairs, excluding the element itself (i, i)
        mask = torch.ones((2 * SSL_BATCH_SIZE, 2 * SSL_BATCH_SIZE), dtype=bool).fill_diagonal_(0).to(self.device)
        
        # Logits are similarity matrix divided by temperature
        sim_scores = similarity_matrix / self.temperature
        
        # Select the positive pairs: the indices (i, i+B) and (i+B, i)
        positives = torch.cat([similarity_matrix[i, i + SSL_BATCH_SIZE].unsqueeze(0) 
                               for i in range(SSL_BATCH_SIZE)] + 
                              [similarity_matrix[i + SSL_BATCH_SIZE, i].unsqueeze(0) 
                               for i in range(SSL_BATCH_SIZE)], dim=0)
        
        # The numerator of the log-loss (positive pair score)
        positives = torch.exp(positives / self.temperature)
        
        # The denominator of the log-loss (sum of all scores except self)
        negatives = (torch.exp(sim_scores) * mask).sum(dim=-1)
        
        # Calculate loss for each sample and return the mean
        loss = -torch.log(positives / negatives)
        return loss.mean()

# --- Pretraining Loop ---
def pretrain_simclr():
    model = SimCLR().to(DEVICE)
    train_loader = get_dataloaders(mode='simclr')
    optimizer = optim.Adam(model.parameters(), lr=SSL_LR)
    criterion = NTXentLoss(temperature=TEMP, device=DEVICE)

    print(f"Starting SimCLR Pretraining for {SSL_EPOCHS} epochs...")
    for epoch in range(SSL_EPOCHS):
        total_loss = 0
        for (images, labels) in train_loader:
            # 'images' is a list containing [view1, view2]
            # We unpack the two views from the list
            x_i = images[0].to(DEVICE)
            x_j = images[1].to(DEVICE)
            
            optimizer.zero_grad()
            
            # Get the contrastive embeddings
            z_i = model(x_i)
            z_j = model(x_j)
            
            loss = criterion(z_i, z_j)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch [{epoch+1}/{SSL_EPOCHS}] Loss: {avg_loss:.4f}")
        
    # Save the encoder (backbone) weights after pretraining
    torch.save(model.encoder.state_dict(), 'simclr_encoder_weights.pth')
    print("SimCLR Encoder saved.")
    return model.encoder

if __name__ == '__main__':
    pretrain_simclr()