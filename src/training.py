from catboost import CatBoostClassifier

class ModelTraining:
    def __init__(self):
        self.model = CatBoostClassifier(
            iterations=200, 
            learning_rate=0.1,
            depth=6, 
            verbose=0
        )

    def train(self, X_train, y_train):
        print("Training model...")
        self.model.fit(X_train, y_train)
        return self.model
