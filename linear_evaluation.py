import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, f1_score
from model import SimCLR, LinearClassifier, resnet18
from data_utils import get_dataloaders
from config import DEVICE, EVAL_EPOCHS, EVAL_LR

def evaluate_model(model, test_loader):
    """Calculates Accuracy and F1-score."""
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='macro')
    return acc, f1

def train_and_evaluate(model, train_loader, test_loader, description):
    """Standard supervised training loop."""
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=EVAL_LR)

    print(f"\n--- Starting {description} Training ---")
    for epoch in range(EVAL_EPOCHS):
        model.train()
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
        if (epoch + 1) % 10 == 0:
            acc, f1 = evaluate_model(model, test_loader)
            print(f"Epoch {epoch+1}/{EVAL_EPOCHS} - Test Accuracy: {acc:.4f}, F1: {f1:.4f}")

    final_acc, final_f1 = evaluate_model(model, test_loader)
    print(f"**{description} Final Results: Accuracy={final_acc:.4f}, F1={final_f1:.4f}**")
    return final_acc, final_f1

def setup_evaluation_models(ssl_encoder_path):
    train_loader, test_loader = get_dataloaders(mode='supervised')
    
    # 1. Baseline: Training from Scratch (TfS)
    tfs_model = resnet18(weights=None)
    tfs_model.fc = nn.Linear(tfs_model.fc.in_features, 10)
    tfs_model.to(DEVICE)
    train_and_evaluate(tfs_model, train_loader, test_loader, "TfS Baseline")

    # 2. Fine-Tuning (FT): ImageNet Pretrained
    # Use official ResNet-18 weights=ResNet18_Weights.IMAGENET1K_V1
    ft_model = resnet18(weights='IMAGENET1K_V1') 
    ft_model.fc = nn.Linear(ft_model.fc.in_features, 10)
    ft_model.to(DEVICE)
    # Important: Fine-tuning usually uses a much lower LR or feature extraction
    train_and_evaluate(ft_model, train_loader, test_loader, "ImageNet Fine-Tuning")

    # 3. Self-Supervised Learning (SSL) - Linear Probe
    # Load the frozen encoder
    ssl_encoder = resnet18(weights=None)
    ssl_encoder.fc = nn.Identity()
    ssl_encoder.load_state_dict(torch.load(ssl_encoder_path))

    # Freeze the weights of the encoder
    for param in ssl_encoder.parameters():
        param.requires_grad = False
    ssl_encoder.eval()

    # Create the full model: Frozen Encoder + Trainable Linear Classifier
    linear_probe_model = nn.Sequential(
        ssl_encoder, 
        LinearClassifier(num_features=512, num_classes=10)
    ).to(DEVICE)
    
    # Only the final classification layer is trainable
    train_and_evaluate(linear_probe_model, train_loader, test_loader, "SimCLR Linear Probe (Frozen)")

if __name__ == '__main__':
    # You must run simclr_pretrain.py first to create 'simclr_encoder_weights.pth'
    setup_evaluation_models('simclr_encoder_weights.pth')