import os
os.environ['PYTHONWARNINGS'] = 'ignore'
import warnings
warnings.filterwarnings('ignore', message='pkg_resources is deprecated as an API')
warnings.filterwarnings('ignore', category=UserWarning)

import numpy as np
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.model_selection import cross_val_score
from sklearn.metrics import confusion_matrix
from hyperopt import hp, STATUS_OK, fmin, tpe, space_eval
from sklearn.model_selection import cross_val_score, StratifiedKFold
from utils.data_loader import load_data
import joblib
import json


def Cat_Boost_Model(X_train, y_train):
    space_catboost = {
        "depth": hp.quniform("depth", 5, 12, 1),
        "iterations": hp.quniform("iterations", 300, 1000, 100),
        "learning_rate": hp.loguniform("learning_rate", np.log(0.005), np.log(0.3)),
        "l2_leaf_reg": hp.loguniform("l2_leaf_reg", np.log(1), np.log(15)),
        "bagging_temperature": hp.uniform("bagging_temperature", 0.5, 2.0),
        "random_strength": hp.uniform("random_strength", 0.1, 1.0), 
        "border_count": hp.choice("border_count", [32, 64, 128, 255])
    }

    def objective_catboost(params):
        params["depth"] = int(params["depth"])
        params["iterations"] = int(params["iterations"])

        model = CatBoostClassifier(
            objective = "MultiClass",
            eval_metric = "MultiClass",
            random_seed = 42,
            verbose = 0,
            thread_count=-1,
            **params
        )

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1_weighted", n_jobs=-1)

        mean_score = scores.mean()
        
        return {'loss': -mean_score, 'status': STATUS_OK}

    best_params = fmin(fn=objective_catboost, space=space_catboost, algo=tpe.suggest, max_evals=100)

    final_params = space_eval(space_catboost, best_params)

    final_params["depth"] = int(final_params["depth"])
    final_params["iterations"] = int(final_params["iterations"])
    final_params["border_count"] = int(final_params["border_count"])

    catboost_model = CatBoostClassifier(
        objective="MultiClass",
        eval_metric="MultiClass",
        random_seed=42,
        verbose=0,
        thread_count=-1,
        **final_params
    )

    catboost_model.fit(X_train, y_train)

    return catboost_model, final_params

if __name__ == "__main__":
    X_train, X_test, y_train, y_test, class_labels = load_data()
    model, params = Cat_Boost_Model(X_train, y_train)
    model.save_model("trained_models/CatBoost/CatBoost_model.cbm")
    with open("trained_models/CatBoost/params.json", "w") as f:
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
    with open("results/CatBoost_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
