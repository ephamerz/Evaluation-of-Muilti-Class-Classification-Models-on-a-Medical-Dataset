import os
os.environ['PYTHONWARNINGS'] = 'ignore'
import warnings
warnings.filterwarnings('ignore', message='pkg_resources is deprecated as an API')
warnings.filterwarnings('ignore', category=UserWarning)

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import cross_val_score,StratifiedKFold
from hyperopt import fmin,tpe,hp,STATUS_OK
from utils.data_loader import load_data
import json
import joblib

def RF_Model(X_train, y_train):
    space={
        "n_estimators":hp.quniform("n_estimators",100,400,50),
        "max_depth":hp.quniform("max_depth",5,20,1),
        "min_samples_split":hp.quniform("min_samples_split",2,10,1),
        "min_samples_leaf":hp.quniform("min_samples_leaf",1,5,1),
        "max_features":hp.choice("max_features",["sqrt","log2",None])
    }

    def objective(params):
        params["n_estimators"]=int(params["n_estimators"])
        params["max_depth"]=int(params["max_depth"])
        params["min_samples_split"]=int(params["min_samples_split"])
        params["min_samples_leaf"]=int(params["min_samples_leaf"])
        model=RandomForestClassifier(random_state=42,n_jobs=-1,**params)
        cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
        scores=cross_val_score(model,X_train,y_train,cv=cv,scoring="accuracy",n_jobs=-1)
        return {'loss':-scores.mean(),'status':STATUS_OK}

    best_params=fmin(fn=objective,space=space,algo=tpe.suggest,max_evals=100)

    for k in ["n_estimators","max_depth","min_samples_split","min_samples_leaf"]:
        best_params[k]=int(best_params[k])
    max_features_options=["sqrt","log2",None]
    best_params["max_features"]=max_features_options[int(best_params["max_features"])]

    rf_model=RandomForestClassifier(random_state=42,n_jobs=-1,**best_params)
    rf_model.fit(X_train,y_train)

    return rf_model, best_params


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, class_labels = load_data()
    model, params = RF_Model(X_train, y_train)
    joblib.dump(model, "trained_models/RandomForest/RF_model.joblib")
    with open("trained_models/RandomForest/params.json", "w") as f:
        json.dump(params, f, indent=2)
    
    y_pred = model.predict(X_test)
    
    report = classification_report(y_test, y_pred, target_names=class_labels)
    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    metrics = {
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "accuracy": accuracy
    }
    with open("results/RF_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)