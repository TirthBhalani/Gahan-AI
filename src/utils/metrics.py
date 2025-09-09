def calculate_iou(boxA, boxB):
    # Calculate the intersection over union (IoU) of two bounding boxes
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)

    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    iou = interArea / float(boxAArea + boxBArea - interArea) if (boxAArea + boxBArea - interArea) > 0 else 0

    return iou


def precision_recall(predictions, ground_truths, iou_threshold=0.5):
    # Calculate precision and recall based on predictions and ground truths
    true_positives = 0
    false_positives = 0
    false_negatives = 0

    for pred in predictions:
        matched = False
        for gt in ground_truths:
            if calculate_iou(pred['bbox'], gt['bbox']) >= iou_threshold:
                matched = True
                break
        if matched:
            true_positives += 1
        else:
            false_positives += 1

    false_negatives = len(ground_truths) - true_positives

    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0

    return precision, recall


def f1_score(precision, recall):
    # Calculate the F1 score
    if precision + recall == 0:
        return 0
    return 2 * (precision * recall) / (precision + recall)