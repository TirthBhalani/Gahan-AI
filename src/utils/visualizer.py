def visualize_predictions(image, predictions, save_path=None):
    import cv2
    import numpy as np

    for pred in predictions:
        class_name = pred['class_name']
        xmin, ymin, xmax, ymax = pred['bbox']
        cutting = pred['Cutting']

        color = (0, 255, 0) if cutting == 1 else (255, 0, 0)
        label = f"{class_name}: {'Cutting' if cutting == 1 else 'No Cutting'}"

        cv2.rectangle(image, (xmin, ymin), (xmax, ymax), color, 2)
        cv2.putText(image, label, (xmin, ymin - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    if save_path:
        cv2.imwrite(save_path, image)

    return image