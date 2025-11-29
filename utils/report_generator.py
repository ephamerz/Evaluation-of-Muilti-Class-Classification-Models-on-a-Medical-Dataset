import matplotlib.pyplot as plt
import seaborn as sns
import json

def plot_cm(cm, labels, title):
    plt.figure(figsize=(12, 12))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=labels, yticklabels=labels)
    plt.title(title)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.show()

def report(path, labels, title):
    with open(path) as f:
        metrics = json.load(f)
    classification_report = metrics["classification_report"]
    cm = metrics["confusion_matrix"]
    accuracy = metrics["accuracy"]
    print(classification_report)
    print(f"Accuracy: {accuracy * 100:.2f}%")
    plot_cm(cm=cm, labels=labels, title=title)