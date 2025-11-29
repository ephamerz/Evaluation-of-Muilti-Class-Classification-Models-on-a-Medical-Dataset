import os
os.environ['PYTHONWARNINGS'] = 'ignore'
import warnings
warnings.filterwarnings('ignore', message='pkg_resources is deprecated as an API')
warnings.filterwarnings('ignore', category=UserWarning)

import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from hyperopt import fmin, tpe, hp, STATUS_OK
from sklearn.model_selection import cross_val_score, StratifiedKFold
from utils.data_loader import load_data
import json


def XGB_Model(X_train, y_train):
    n_classes = np.unique(y_train).shape[0]

    space = {
        "learning_rate": hp.loguniform("learning_rate", -3, -1),
        "max_depth": hp.quniform("max_depth", 3, 8, 1),
        "n_estimators": hp.quniform("n_estimators", 200, 500, 100),
        "subsample": hp.uniform("subsample", 0.5, 1.0),
        "colsample_bytree": hp.uniform("colsample_bytree", 0.5, 1.0),
        "reg_lambda": hp.loguniform("reg_lambda", -4, -1)
    }

    def objective(params):
        params["max_depth"] = int(params["max_depth"])
        params["n_estimators"] = int(params["n_estimators"])

        model = XGBClassifier(
            objective="multi:softprob",
            num_class=len(class_labels),
            eval_metric="mlogloss",
            random_state=42,
            n_jobs=-1,
            **params
        )
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)

        mean_score = scores.mean()
        return {'loss': -mean_score, 'status': STATUS_OK}
    
    best_params = fmin(fn=objective, space=space, algo=tpe.suggest, max_evals=100)
    for k in ["max_depth", "n_estimators"]:
        best_params[k] = int(best_params[k])
    for k in ["learning_rate", "subsample", "colsample_bytree", "reg_lambda"]:
        best_params[k] = float(best_params[k])

    xgb_model = XGBClassifier(
        objective="multi:softprob",
        num_class=n_classes,
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1,
        **best_params)


    xgb_model.fit(X_train, y_train)

    return xgb_model, best_params


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, class_labels = load_data()
    model, params = XGB_Model(X_train, y_train)
    model.save_model("trained_models/XGB/XGB_model.json")
    with open("trained_models/XGB/params.json", "w") as f:
        json.dump(params, f, indent=2)
    
    y_pred = model.predict(X_test)
    
    #Report
    report = classification_report(y_test, y_pred, target_names=class_labels)
    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    metrics = {
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "accuracy": accuracy
    }
    with open("results/XGB_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

