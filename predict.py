import torch
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
import os
import argparse

class EyeDiseasePredictor:
    """Load trained model and predict on new images"""
    
    def __init__(self, model_path, class_names, model_name='resnet50', img_size=224):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.class_names = class_names
        self.img_size = img_size
        
        # Load model
        self.model = self._load_model(model_path, len(class_names), model_name)
        self.model.eval()
        
        # Define transform
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        print(f"Model loaded on {self.device}")
    
    def _load_model(self, model_path, num_classes, model_name):
        """Load the trained model"""
        if model_name == 'resnet50':
            model = models.resnet50(pretrained=False)
            model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
        elif model_name == 'efficientnet_b0':
            model = models.efficientnet_b0(pretrained=False)
            model.classifier[1] = torch.nn.Linear(
                model.classifier[1].in_features, num_classes
            )
        elif model_name == 'densenet121':
            model = models.densenet121(pretrained=False)
            model.classifier = torch.nn.Linear(
                model.classifier.in_features, num_classes
            )
        else:
            raise ValueError(f"Unknown model: {model_name}")
        
        model.load_state_dict(torch.load(model_path, map_location=self.device))
        return model.to(self.device)
    
    def predict_image(self, image_path, top_k=3):
        """
        Predict disease for a single image
        
        Args:
            image_path: Path to the image
            top_k: Return top K predictions
            
        Returns:
            List of tuples (class_name, probability)
        """
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Predict
        with torch.no_grad():
            outputs = self.model(image_tensor)
            probabilities = F.softmax(outputs, dim=1)[0]
        
        # Get top K predictions
        top_probs, top_indices = torch.topk(probabilities, top_k)
        
        predictions = []
        for prob, idx in zip(top_probs, top_indices):
            predictions.append((
                self.class_names[idx.item()],
                prob.item() * 100
            ))
        
        return predictions
    
    def predict_batch(self, image_folder):
        """Predict for all images in a folder"""
        results = {}
        
        image_files = [f for f in os.listdir(image_folder) 
                      if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        for img_file in image_files:
            img_path = os.path.join(image_folder, img_file)
            predictions = self.predict_image(img_path)
            results[img_file] = predictions
        
        return results


def main():
    parser = argparse.ArgumentParser(description='Eye Disease Prediction')
    parser.add_argument('--image', type=str, help='Path to single image')
    parser.add_argument('--folder', type=str, help='Path to folder of images')
    parser.add_argument('--model', type=str, default='best_model.pth', 
                       help='Path to trained model')
    parser.add_argument('--model-name', type=str, default='resnet50',
                       choices=['resnet50', 'efficientnet_b0', 'densenet121'],
                       help='Model architecture')
    
    args = parser.parse_args()
    
    # Define class names
    class_names = [
        'cataract',
        'diabetic_retinopathy',
        'glaucoma',
        'normal'
    ]
    
    # Initialize predictor
    predictor = EyeDiseasePredictor(
        model_path=args.model,
        class_names=class_names,
        model_name=args.model_name
    )
    
    # Single image prediction
    if args.image:
        print(f"\nPredicting: {args.image}")
        print("-" * 50)
        predictions = predictor.predict_image(args.image, top_k=3)
        
        for i, (class_name, prob) in enumerate(predictions, 1):
            print(f"{i}. {class_name}: {prob:.2f}%")
    
    # Batch prediction
    elif args.folder:
        print(f"\nPredicting all images in: {args.folder}")
        print("-" * 50)
        results = predictor.predict_batch(args.folder)
        
        for img_file, predictions in results.items():
            print(f"\n{img_file}:")
            for i, (class_name, prob) in enumerate(predictions, 1):
                print(f"  {i}. {class_name}: {prob:.2f}%")
    
    else:
        print("Please provide either --image or --folder argument")


if __name__ == "__main__":
    # python predict.py --image path/to/eye_image.jpg
    # python predict.py --folder path/to/images_folder
    main()
