import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
import os
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# ============================================================================
# CONFIGURATION
# ============================================================================
class Config:
    DATA_DIR = './dataset'
    
    # Training params
    BATCH_SIZE = 32
    NUM_EPOCHS = 20
    LEARNING_RATE = 0.001
    IMG_SIZE = 224
    NUM_WORKERS = 4
    
    # Model
    MODEL_NAME = 'resnet50'  # or 'efficientnet_b0', 'densenet121'
    PRETRAINED = True
    
    # Device
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Split ratios
    TRAIN_SPLIT = 0.7
    VAL_SPLIT = 0.15
    TEST_SPLIT = 0.15


# ============================================================================
# DATASET CLASS
# ============================================================================
class EyeDiseaseDataset(Dataset):
    """Custom dataset for eye disease images"""
    
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)
        
        return image, label


# ============================================================================
# DATA PREPARATION
# ============================================================================
def load_dataset(data_dir):
    """
    Load dataset from directory structure.
    Assumes structure: data_dir/class_name/image.jpg
    """
    image_paths = []
    labels = []
    class_names = []
    
    # Get all class folders
    class_folders = sorted([d for d in os.listdir(data_dir) 
                           if os.path.isdir(os.path.join(data_dir, d))])
    
    print(f"\nFound {len(class_folders)} classes:")
    for idx, class_name in enumerate(class_folders):
        print(f"  {idx}: {class_name}")
        class_names.append(class_name)
        
        class_path = os.path.join(data_dir, class_name)
        images = [f for f in os.listdir(class_path) 
                 if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        for img_name in images:
            image_paths.append(os.path.join(class_path, img_name))
            labels.append(idx)
    
    return np.array(image_paths), np.array(labels), class_names


def split_dataset(image_paths, labels, train_ratio=0.7, val_ratio=0.15):
    """Split dataset into train, validation, and test sets"""
    from sklearn.model_selection import train_test_split
    
    # First split: train and temp (val + test)
    X_train, X_temp, y_train, y_temp = train_test_split(
        image_paths, labels, train_size=train_ratio, 
        stratify=labels, random_state=42
    )
    
    # Second split: val and test
    val_ratio_adjusted = val_ratio / (1 - train_ratio)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, train_size=val_ratio_adjusted,
        stratify=y_temp, random_state=42
    )
    
    return X_train, X_val, X_test, y_train, y_val, y_test


def get_transforms():
    """Define data augmentation and preprocessing transforms"""
    
    train_transform = transforms.Compose([
        transforms.Resize((Config.IMG_SIZE, Config.IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    val_test_transform = transforms.Compose([
        transforms.Resize((Config.IMG_SIZE, Config.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    return train_transform, val_test_transform


# ============================================================================
# MODEL
# ============================================================================
def create_model(num_classes):
    """Create and return the CNN model"""
    
    if Config.MODEL_NAME == 'resnet50':
        model = models.resnet50(pretrained=Config.PRETRAINED)
        num_features = model.fc.in_features
        model.fc = nn.Linear(num_features, num_classes)
    
    elif Config.MODEL_NAME == 'efficientnet_b0':
        model = models.efficientnet_b0(pretrained=Config.PRETRAINED)
        num_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(num_features, num_classes)
    
    elif Config.MODEL_NAME == 'densenet121':
        model = models.densenet121(pretrained=Config.PRETRAINED)
        num_features = model.classifier.in_features
        model.classifier = nn.Linear(num_features, num_classes)
    
    else:
        raise ValueError(f"Unknown model: {Config.MODEL_NAME}")
    
    return model.to(Config.DEVICE)


# ============================================================================
# TRAINING
# ============================================================================
def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(dataloader, desc='Training')
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Statistics
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        pbar.set_postfix({'loss': running_loss/len(dataloader), 
                         'acc': 100.*correct/total})
    
    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100. * correct / total
    
    return epoch_loss, epoch_acc


def validate(model, dataloader, criterion, device):
    """Validate the model"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc='Validating'):
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100. * correct / total
    
    return epoch_loss, epoch_acc


def train_model(model, train_loader, val_loader, num_epochs):
    """Complete training loop"""
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=Config.LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', 
                                                      factor=0.5, patience=3)
    
    best_val_acc = 0.0
    history = {'train_loss': [], 'train_acc': [], 
               'val_loss': [], 'val_acc': []}
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        print("-" * 50)
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, 
                                           optimizer, Config.DEVICE)
        
        # Validate
        val_loss, val_acc = validate(model, val_loader, criterion, Config.DEVICE)
        
        # Update learning rate
        scheduler.step(val_loss)
        
        # Save history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'best_model.pth')
            print(f"✓ Saved best model (Val Acc: {val_acc:.2f}%)")
    
    return history


# ============================================================================
# EVALUATION
# ============================================================================
def evaluate_model(model, test_loader, class_names):
    """Comprehensive evaluation on test set"""
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc='Testing'):
            images = images.to(Config.DEVICE)
            outputs = model(images)
            _, predicted = outputs.max(1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
    
    # Classification report
    print("\n" + "="*70)
    print("CLASSIFICATION REPORT")
    print("="*70)
    print(classification_report(all_labels, all_preds, 
                                target_names=class_names))
    
    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
    print("\n✓ Confusion matrix saved as 'confusion_matrix.png'")
    
    # Overall accuracy
    accuracy = 100. * np.sum(np.array(all_preds) == np.array(all_labels)) / len(all_labels)
    print(f"\nTest Accuracy: {accuracy:.2f}%")
    
    return accuracy


def plot_training_history(history):
    """Plot training curves"""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Loss
    axes[0].plot(history['train_loss'], label='Train Loss')
    axes[0].plot(history['val_loss'], label='Val Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training and Validation Loss')
    axes[0].legend()
    axes[0].grid(True)
    
    # Accuracy
    axes[1].plot(history['train_acc'], label='Train Acc')
    axes[1].plot(history['val_acc'], label='Val Acc')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].set_title('Training and Validation Accuracy')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
    print("✓ Training curves saved as 'training_history.png'")


# ============================================================================
# MAIN
# ============================================================================
def main():
    print("="*70)
    print("EYE DISEASE CLASSIFICATION - CNN TRAINING")
    print("="*70)
    print(f"Device: {Config.DEVICE}")
    print(f"Model: {Config.MODEL_NAME}")
    print(f"Image Size: {Config.IMG_SIZE}x{Config.IMG_SIZE}")
    print(f"Batch Size: {Config.BATCH_SIZE}")
    print(f"Epochs: {Config.NUM_EPOCHS}")
    
    # Load dataset
    print("\n[1/6] Loading dataset...")
    image_paths, labels, class_names = load_dataset(Config.DATA_DIR)
    num_classes = len(class_names)
    print(f"Total images: {len(image_paths)}")
    print(f"Number of classes: {num_classes}")
    
    # Split dataset
    print("\n[2/6] Splitting dataset...")
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(
        image_paths, labels, Config.TRAIN_SPLIT, Config.VAL_SPLIT
    )
    print(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
    
    # Create datasets and dataloaders
    print("\n[3/6] Creating dataloaders...")
    train_transform, val_test_transform = get_transforms()
    
    train_dataset = EyeDiseaseDataset(X_train, y_train, train_transform)
    val_dataset = EyeDiseaseDataset(X_val, y_val, val_test_transform)
    test_dataset = EyeDiseaseDataset(X_test, y_test, val_test_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE, 
                             shuffle=True, num_workers=Config.NUM_WORKERS)
    val_loader = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE, 
                           shuffle=False, num_workers=Config.NUM_WORKERS)
    test_loader = DataLoader(test_dataset, batch_size=Config.BATCH_SIZE, 
                            shuffle=False, num_workers=Config.NUM_WORKERS)
    
    # Create model
    print("\n[4/6] Creating model...")
    model = create_model(num_classes)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Train
    print("\n[5/6] Training model...")
    history = train_model(model, train_loader, val_loader, Config.NUM_EPOCHS)
    
    # Load best model and evaluate
    print("\n[6/6] Evaluating on test set...")
    model.load_state_dict(torch.load('best_model.pth'))
    test_accuracy = evaluate_model(model, test_loader, class_names)
    
    # Plot training history
    plot_training_history(history)
    
    print("\n" + "="*70)
    print("TRAINING COMPLETE!")
    print("="*70)
    print(f"Best model saved as 'best_model.pth'")
    print(f"Final test accuracy: {test_accuracy:.2f}%")
    print("\nFiles generated:")
    print("  - best_model.pth (trained model)")
    print("  - confusion_matrix.png")
    print("  - training_history.png")


if __name__ == "__main__":
    main()
