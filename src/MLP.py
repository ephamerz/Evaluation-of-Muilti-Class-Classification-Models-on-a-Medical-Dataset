import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from keras.models import Sequential
from keras.layers import Dense, Dropout, Input
from keras.optimizers import Adam
from keras.callbacks import EarlyStopping
import keras_tuner as kt
from utils.data_loader import load_data
import json

def MLP_model(X_train, y_train):
    input_shape = X_train.shape[1]
    n_classes = np.unique(y_train).shape[0]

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
            loss="sparse_categorical_crossentropy",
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
    best_params = tuner.get_best_hyperparameters(1)[0]
    best_params = best_params.values
    
    best_model.fit(X_train, y_train)

    return best_model, best_params

if __name__ == "__main__":
    X_train, X_test, y_train, y_test, class_labels = load_data()
    model, params = MLP_model(X_train, y_train)
    model.save("trained_models/MLP/MLP_model.keras")
    with open("trained_models/MLP/params.json", "w") as f:
        json.dump(params, f, indent=2)

    y_pred = model.predict(X_test)
    y_pred = np.argmax(y_pred, axis=1)

    #Report
    report = classification_report(y_test, y_pred, target_names=class_labels)
    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    metrics = {
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "accuracy": accuracy
    }
    with open("results/MLP_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)



    