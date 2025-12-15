import torch.nn as nn
from torchvision.models import resnet18
from config import PROJECTION_DIM

class SimCLR(nn.Module):
    def __init__(self, projection_dim=PROJECTION_DIM):
        super().__init__()
        
        # 1. Encoder (f): ResNet-18 backbone
        self.encoder = resnet18(weights=None)
        
        # Remove the final classification layer
        num_ftrs = self.encoder.fc.in_features
        self.encoder.fc = nn.Identity() 
        
        # 2. Projection Head (g): MLP for contrastive learning
        # Maps features h (512-dim) to embeddings z (projection_dim=128)
        self.projection_head = nn.Sequential(
            nn.Linear(num_ftrs, num_ftrs),
            nn.ReLU(inplace=True),
            nn.Linear(num_ftrs, projection_dim)
        )

    def forward(self, x):
        # h: feature vector from the encoder (B, 512)
        h = self.encoder(x) 
        
        # z: embedding vector from the projection head (B, 128)
        z = self.projection_head(h)
        return z
        
# --- Linear Classifier for Downstream Tasks ---

class LinearClassifier(nn.Module):
    def __init__(self, num_features=512, num_classes=10):
        super().__init__()
        self.fc = nn.Linear(num_features, num_classes)

    def forward(self, x):
        return self.fc(x)