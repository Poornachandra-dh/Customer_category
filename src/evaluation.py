from sklearn.metrics import accuracy_score, classification_report

class ModelEvaluation:
    def evaluate(self, model, X_test, y_test):
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        print("Accuracy:", acc)
        print("Classification Report:\n", classification_report(y_test, preds))
