import os
os.environ['PYTHONWARNINGS'] = 'ignore'
import warnings
warnings.filterwarnings('ignore', message='pkg_resources is deprecated as an API')
warnings.filterwarnings('ignore', category=UserWarning)

import lightgbm as lgb
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.model_selection import cross_val_score
from hyperopt import hp, STATUS_OK, fmin, tpe
from sklearn.model_selection import cross_val_score, StratifiedKFold
from data_loader import load_data
from sklearn.preprocessing import LabelEncoder
import json

def LightGBM_Model(X_train, y_train):
    n_classes = np.unique(y_train).shape[0]

    space_lgbm = {
        "learning_rate": hp.loguniform("learning_rate", -3, -1),
        "num_leaves": hp.quniform("num_leaves", 15, 60, 1),
        "max_depth": hp.quniform("max_depth", 3, 10, 1),
        "n_estimators": hp.quniform("n_estimators", 200, 500, 100),
        "subsample": hp.uniform("subsample", 0.5, 1.0),
        "colsample_bytree": hp.uniform("colsample_bytree", 0.5, 1.0),
        "lambda_l2": hp.loguniform("lambda_l2", -4, -1),
        "lambda_l1": hp.loguniform("lambda_l1", -4, -1),
    }

    def objective_lgbm(params):
        params["num_leaves"] = int(params["num_leaves"])
        params["max_depth"] = int(params["max_depth"])
        params["n_estimators"] = int(params["n_estimators"])

        model = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=n_classes,
            random_state=42,
            n_jobs=-1,
            class_weight='balanced', 
            **params
        )
        
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1_weighted", n_jobs=-1)

        mean_score = scores.mean()
        
        return {'loss': -mean_score, 'status': STATUS_OK}
    

    best_params = fmin(fn=objective_lgbm, space=space_lgbm, algo=tpe.suggest, max_evals=100)

    integer_keys = ["num_leaves", "max_depth", "n_estimators"]
    for k in integer_keys:
        best_params[k] = int(best_params[k])

    float_keys = ["learning_rate", "subsample", "colsample_bytree", "lambda_l2", "lambda_l1"]
    for k in float_keys:
        best_params[k] = float(best_params[k])

    lgbm_model = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=n_classes,
        random_state=42,
        n_jobs=-1,
        class_weight='balanced',
        **best_params
    )

    lgbm_model.fit(X_train, y_train)

    return lgbm_model, best_params

if __name__ == "__main__":
    X_train, X_test, y_train, y_test, class_labels = load_data()

    le = LabelEncoder()
    le.fit(class_labels)

    y_train = le.transform(y_train)

    model, params = LightGBM_Model(X_train, y_train)
    model.save_model("trained_models/LightGBM/LightGBM_model.json")
    with open("trained_models/LightGBM/params.json", "w") as f:
        json.dump(params, f, indent=2)
    
    y_pred_encoded = model.predict(X_test)

    y_pred = le.inverse_transform(y_pred_encoded)

    if np.issubdtype(y_test.dtype, np.number):
        y_test_labels = le.inverse_transform(y_test)
    else:
        y_test_labels = y_test
    
    #Report
    report = classification_report(y_test, y_pred, target_names=class_labels)
    accuracy = accuracy_score(y_test, y_pred)

    cm = confusion_matrix(y_test, y_pred, labels = class_labels)

    metrics = {
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "accuracy": accuracy
    }
    with open("results/LightGBM_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
