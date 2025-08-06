from ultralytics import YOLO
import joblib
import os
import cv2
import numpy as np
import yaml
import torch
import matplotlib.pyplot as plt
import seaborn as sns

def preprocessing(image):
    image = image / 255.0
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = image.transpose(2, 0, 1)
    return image

def train_model():  
    data_yaml = "Dataset/data.yaml"   
    model_size = "yolov8n.pt"
    epochs = 50
    batch_size = 16
    img_size = 640
    learning_rate = 0.001
    optimizer = "Adam"
    device = "cuda"

    model = YOLO(model_size)

    results = model.train(
        data=data_yaml,
        epochs=epochs,
        batch=batch_size,
        imgsz=img_size,
        lr0=learning_rate,
        optimizer=optimizer,
        device=device,
        workers=2,
        patience=20,
        verbose=True
    )
    print("Training complete. Weights saved to 'runs/detect/train/weights/best.pt'")
    return "runs/detect/train/weights/best.pt"

def detect_animals(weights_path="runs/detect/train/weights/best.pt"):
    source = "cat.png"

    model = YOLO(weights_path)

    prediction_results = model.predict(
        source=source,
        show=True,
        save=True
    )

    metrics = model.val(data="Dataset/data.yaml", save_json=True)
    return metrics

def performance(metrics, data_yaml_path="Dataset/data.yaml"):
    try:
        with open(data_yaml_path, "r") as f:
            data = yaml.safe_load(f)
            class_names = data["names"]
    except FileNotFoundError:
        print(f"Warning: {data_yaml_path} not found. Using default class names.")
        class_names = [f"class_{i}" for i in range(10)]

    matrix = metrics.confusion_matrix.matrix
    true_positives = np.diag(matrix)
    precision = true_positives / (matrix.sum(axis=0) + 1e-6)
    recall = true_positives / (matrix.sum(axis=1) + 1e-6)
    overall_accuracy = np.sum(true_positives) / np.sum(matrix)

    print("=" * 60)
    print("CONFUSION MATRIX")
    print("=" * 60)
    print(matrix)
    print("=" * 60)
    print("METRICS SUMMARY")
    print("=" * 60)
    print(f"Overall Accuracy     : {overall_accuracy:.3f}")
    print(f"Macro Avg Recall (R1): {np.mean(recall):.3f}")
    print(f"Macro Avg Precision  : {np.mean(precision):.3f}")

    plt.figure(figsize=(10, 8))
    sns.heatmap(matrix, annot=True, fmt='d', cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    os.makedirs("my_metrics", exist_ok=True)
    plt.savefig("my_metrics/confusion_matrix.png")
    plt.close()

if __name__ == "__main__":
    try:
        user = input("Write 1 to train and then detect, or 2 to only detect using existing trained weights: ")
        mode = int(user)

        if mode == 1:
            print("Starting training...")
            trained_weights_path = train_model()
            print("Starting detection using trained weights...")
            results = detect_animals(trained_weights_path)
            performance(results)
        elif mode == 2:
            print("Starting detection with saved weights...")
            results = detect_animals("runs/detect/train/weights/best.pt")
            performance(results)
        else:
            print("Invalid option. Enter 1 or 2.")
    except ValueError:
        print("Please enter a valid number (1 or 2).")
    except Exception as e:
        print(f"An error has occurred: {e}")
