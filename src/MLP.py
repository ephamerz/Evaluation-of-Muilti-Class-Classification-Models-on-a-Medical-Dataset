import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import seaborn as sns
import matplotlib.pyplot as plt
from keras.models import Sequential
from keras.layers import Dense, Dropout, Input
from keras.optimizers import Adam
from keras.callbacks import EarlyStopping
import keras_tuner as kt
from keras.utils import to_categorical
from sklearn.preprocessing import LabelEncoder

def MLP_model(X_train, X_test, y_train, y_test, class_labels):
    encoder = LabelEncoder()
    y_train = encoder.fit_transform(y_train)
    y_test = encoder.transform(y_test)

    y_train = to_categorical(y_train)

    input_shape = X_train.shape[1]
    n_classes = y_train.shape[1]

    def build_model(hp):
        model = Sequential()
        model.add(Input(shape=(input_shape,)))
        model.add(Dense(
            hp.Int("units1", min_value=64, max_value=256, step=32),
            activation="relu"
        ))
        model.add(Dropout(
            hp.Float("dropout1", min_value=0.1, max_value=0.5, step=0.1)
        ))
        model.add(Dense(
            hp.Int("units2", min_value=32, max_value=128, step=32),
            activation="relu"
        ))
        model.add(Dropout(
            hp.Float("dropout2", min_value=0.1, max_value=0.5, step=0.1)
        ))
        model.add(Dense(n_classes, activation="softmax"))
        
        learning_rate = hp.Float("lr", min_value=1e-4, max_value=1e-2, sampling="log")

        model.compile(
            optimizer=Adam(learning_rate=learning_rate),
            loss="categorical_crossentropy",
            metrics=["accuracy"]
        )
        
        return model
    
    tuner = kt.BayesianOptimization(
        hypermodel=build_model,
        objective="val_accuracy",
        max_trials=10,
        directory="tuner_logs",
        project_name="mlp_opt"
    )

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    )

    tuner.search(
        X_train, y_train,
        validation_split=0.2,
        epochs=15,
        batch_size=64,
        callbacks=[early_stop],
        verbose=1
    )

    best_model = tuner.get_best_models(1)[0]

    y_pred = best_model.predict(X_test)
    y_pred = np.argmax(y_pred, axis=1)

    #Report
    accuracy = accuracy_score(y_test, y_pred)
    print(classification_report(y_test, y_pred, target_names=class_labels))
    print(f"Accuracy: {accuracy}")

    #Plot confusion matrix
    plt.figure(figsize=(12, 12))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=class_labels, yticklabels=class_labels)
    plt.title("Confustion Matrix for MLP model")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.show()

    return best_model
    