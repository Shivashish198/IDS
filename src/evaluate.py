from sklearn.metrics import accuracy_score,classification_report,confusion_matrix

def evaluate(model,x_test,y_test): 
    print('Evaluating model...')
    pred = model.predict(x_test)
    metrics = {
        'Accuracy' : accuracy_score(y_test,pred),
        'Classification Report' : classification_report(y_test,pred,output_dict=True),
        'Confusion Matrix' : confusion_matrix(y_test,pred)
    }
    return metrics
    