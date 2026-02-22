# Quick Reference - Eye Disease CNN

## Setup
```bash
# Install dependencies
pip install -r requirements.txt
```

## Essential Commands

### Train the Model
```bash
python eye_disease_cnn.py
```

### Make Predictions
```bash
# Single image
python predict.py --image my_eye_scan.jpg

# Folder of images
python predict.py --folder ./test_images/

# Use a different model
python predict.py --image test.jpg --model-name efficientnet_b0
```

## Before You Start

1. **Update data path** in `eye_disease_cnn.py`:
   ```python
   DATA_DIR = './eye_diseases_dataset'  # Your path here
   ```

2. **Update class names** in `predict.py`:
   ```python
   class_names = ['cataract', 'diabetic_retinopathy', 'glaucoma', 'normal']
   ```

## Key Parameters to Tune

In `eye_disease_cnn.py`:
```python
BATCH_SIZE = 32       # ↓ if GPU memory error, ↑ if training too slow
NUM_EPOCHS = 20       # ↑ for better accuracy
LEARNING_RATE = 0.001 # ↓ if loss is unstable
IMG_SIZE = 224        # ↓ if GPU memory error
MODEL_NAME = 'resnet50'  # Options: resnet50, efficientnet_b0, densenet121
```

## What Models to Try

| Model | Speed | Accuracy | When to Use |
|-------|-------|----------|-------------|
| **ResNet50** | Medium | High | Default choice, best balance |
| **EfficientNet-B0** | Fast | Medium-High | Limited GPU, need speed |
| **DenseNet121** | Slow | High | Have powerful GPU, max accuracy |

## Output Files

After training:
- `best_model.pth` - Your trained model
- `confusion_matrix.png` - Shows which classes get confused
- `training_history.png` - Loss/accuracy curves
