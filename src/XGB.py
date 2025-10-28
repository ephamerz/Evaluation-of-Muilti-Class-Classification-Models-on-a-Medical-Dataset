from xgboost import XGBClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import LabelEncoder
import seaborn as sns
import matplotlib.pyplot as plt

def XGB_Model(X_train, X_test, y_train, y_test, class_labels):
    xgb_model = XGBClassifier(
    objective='multi:softprob',
    num_class=len(y_train.unique()),
    learning_rate=0.1,
    max_depth=6,
    n_estimators=400,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1,
    eval_metric='mlogloss'
)

    #Integer Encoding for XGB
    encoder = LabelEncoder()
    y_train = encoder.fit_transform(y_train)
    y_test = encoder.transform(y_test)

    #Train and Predict
    xgb_model.fit(X_train, y_train)
    y_pred = xgb_model.predict(X_test)

    #Transform back to the original labels for plotting 
    y_test = encoder.inverse_transform(y_test)
    y_pred = encoder.inverse_transform(y_pred)    

    #Report
    accuracy = accuracy_score(y_test, y_pred)
    print(classification_report(y_test, y_pred, target_names=class_labels))
    print(f"Accuracy: {accuracy}")

    #Plot confusion matrix
    plt.figure(figsize=(12, 12))
    cm = confusion_matrix(y_test, y_pred, labels=class_labels)
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=class_labels, yticklabels=class_labels)
    plt.title("Confustion Matrix for XGB Classifier")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.show()

    return xgb_model