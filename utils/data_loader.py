import numpy as np

def load_data():
    X_train = np.load("data/processed_data/X_train.npy")
    X_test = np.load("data/processed_data/X_test.npy")
    y_train = np.load("data/processed_data/y_train.npy")
    y_test = np.load("data/processed_data/y_test.npy")
    class_labels = np.load("data/processed_data/class_labels.npy", allow_pickle=True)
    return X_train, X_test, y_train, y_test, class_labels

