from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report,confusion_matrix,accuracy_score
from sklearn.model_selection import cross_val_score,StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from hyperopt import fmin,tpe,hp,STATUS_OK
import seaborn as sns
import matplotlib.pyplot as plt


def LR_Model(X_train,X_test,y_train,y_test,class_labels):

    encoder=LabelEncoder()
    y_train=encoder.fit_transform(y_train)
    y_test=encoder.transform(y_test)


    space={
        "C":hp.loguniform("C",-4,2),
        "penalty":hp.choice("penalty",["l2","none"]),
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
    y_pred=lr_model.predict(X_test)


    y_test=encoder.inverse_transform(y_test)
    y_pred=encoder.inverse_transform(y_pred)
    accuracy=accuracy_score(y_test,y_pred)


    print("Classification Report (Logistic Regression):")
    print(classification_report(y_test,y_pred,target_names=class_labels))
    print(f"Accuracy: {accuracy}")


    plt.figure(figsize=(10,8))
    cm=confusion_matrix(y_test,y_pred,labels=class_labels)
    sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',xticklabels=class_labels,yticklabels=class_labels)
    plt.title("Confusion Matrix - Logistic Regression")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.show()


    return lr_model
