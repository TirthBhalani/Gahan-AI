class ObjectDetectionModel:
    def __init__(self, model_type='YOLOv5', num_classes=2):
        self.model_type = model_type
        self.num_classes = num_classes
        self.model = self.load_model()

    def load_model(self):
        if self.model_type == 'YOLOv5':
            # Load YOLOv5 model
            from yolov5 import YOLOv5
            model = YOLOv5('yolov5s.pt', device='cuda')  # Load pre-trained YOLOv5 model
        elif self.model_type == 'Faster R-CNN':
            # Load Faster R-CNN model
            import torchvision.models as models
            model = models.detection.fasterrcnn_resnet50_fpn(pretrained=True)
            model.eval()
        else:
            raise ValueError("Unsupported model type. Choose 'YOLOv5' or 'Faster R-CNN'.")
        return model

    def predict(self, images):
        predictions = self.model(images)
        return predictions

    def post_process(self, predictions, threshold=0.5):
        # Process predictions to filter out low confidence detections
        processed_predictions = []
        for prediction in predictions:
            boxes = prediction['boxes'][prediction['scores'] > threshold]
            labels = prediction['labels'][prediction['scores'] > threshold]
            scores = prediction['scores'][prediction['scores'] > threshold]
            processed_predictions.append({'boxes': boxes, 'labels': labels, 'scores': scores})
        return processed_predictions

    def save_model(self, path):
        # Save the trained model
        torch.save(self.model.state_dict(), path)

    def load_model_weights(self, path):
        # Load model weights
        self.model.load_state_dict(torch.load(path))