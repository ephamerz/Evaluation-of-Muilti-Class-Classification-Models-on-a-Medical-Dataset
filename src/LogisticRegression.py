import os
os.environ['PYTHONWARNINGS'] = 'ignore'
import warnings
warnings.filterwarnings('ignore', message='pkg_resources is deprecated as an API')
warnings.filterwarnings('ignore', category=UserWarning)

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report,confusion_matrix,accuracy_score
from sklearn.model_selection import cross_val_score,StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from hyperopt import fmin,tpe,hp,STATUS_OK
from utils.data_loader import load_data
import json
import joblib

def LR_Model(X_train, y_train):
    space={
        "C":hp.loguniform("C",-4,2),
        "penalty":hp.choice("penalty",["l2", None]),
        "solver":hp.choice("solver",["lbfgs","saga"]),
        "max_iter":hp.quniform("max_iter",100,500,50)
    }

    def objective(params):
        params["max_iter"]=int(params["max_iter"])
        if params["penalty"]=="none" and params["solver"] not in ["lbfgs","saga"]:
            return {'loss':1.0,'status':STATUS_OK}
        model=LogisticRegression(random_state=42,n_jobs=-1,**params)
        cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
        scores=cross_val_score(model,X_train,y_train,cv=cv,scoring="accuracy",n_jobs=-1)
        return {'loss':-scores.mean(),'status':STATUS_OK}


    best_params=fmin(fn=objective,space=space,algo=tpe.suggest,max_evals=100)

    best_params["C"]=float(best_params["C"])
    best_params["max_iter"]=int(best_params["max_iter"])
    penalty_options=["l2","none"]
    solver_options=["lbfgs","saga"]
    best_params["penalty"]=penalty_options[int(best_params["penalty"])]
    best_params["solver"]=solver_options[int(best_params["solver"])]


    lr_model=LogisticRegression(random_state=42,n_jobs=-1,**best_params)
    lr_model.fit(X_train,y_train)
    
    return lr_model, best_params

if __name__ == "__main__":
    X_train, X_test, y_train, y_test, class_labels = load_data()
    model, params = LR_Model(X_train, y_train)
    joblib.dump(model, "trained_models/LogisticRegression/LR.joblib")
    with open("trained_models/LogisticRegression/params.json", "w") as f:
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
    with open("results/LR_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
