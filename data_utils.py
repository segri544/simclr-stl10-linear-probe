import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader
from config import DATASET_ROOT, SSL_BATCH_SIZE, EVAL_BATCH_SIZE, NUM_WORKERS

IMAGE_SIZE = 96 # STL-10 images are 96x96

class ContrastiveTransformations:
    """Applies the strong SimCLR augmentations twice to generate a positive pair."""
    def __init__(self, base_transforms, n_views=2):
        self.base_transforms = base_transforms
        self.n_views = n_views
        
    def __call__(self, x):
        return [self.base_transforms(x) for i in range(self.n_views)]

def get_simclr_augmentations():
    """Defines the strong SimCLR augmentation pipeline."""
    return transforms.Compose([
        transforms.RandomResizedCrop(size=IMAGE_SIZE, scale=(0.08, 1.0)), 
        transforms.RandomHorizontalFlip(), 
        transforms.RandomApply([
            transforms.ColorJitter(brightness=0.8, contrast=0.8, saturation=0.8, hue=0.2)
        ], p=0.8),
        transforms.RandomGrayscale(p=0.2),
        transforms.GaussianBlur(kernel_size=int(0.1 * IMAGE_SIZE)), 
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)) 
    ])

def get_eval_transforms():
    """Defines standard transformations for evaluation (TfS, FT, Linear Probe)."""
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)) 
    ])

def get_dataloaders(mode='simclr'):
    if mode == 'simclr':
        dataset = datasets.STL10(
            root=DATASET_ROOT, 
            split='unlabeled', 
            download=True,
            transform=ContrastiveTransformations(get_simclr_augmentations())
        )
        loader = DataLoader(
            dataset, 
            batch_size=SSL_BATCH_SIZE,
            shuffle=True, 
            drop_last=True,
            num_workers=NUM_WORKERS
        )
        return loader
    
    elif mode == 'supervised':
        # Use the labeled training split (5000 images)
        train_dataset = datasets.STL10(
            root=DATASET_ROOT, 
            split='train', 
            download=True,
            transform=get_eval_transforms()
        )
        # Use the standard test split for evaluation
        test_dataset = datasets.STL10(
            root=DATASET_ROOT, 
            split='test', 
            download=True,
            transform=get_eval_transforms()
        )
        train_loader = DataLoader(train_dataset, batch_size=EVAL_BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
        test_loader = DataLoader(test_dataset, batch_size=EVAL_BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
        return train_loader, test_loader
    
    else:
        raise ValueError("Mode must be 'simclr' or 'supervised'")