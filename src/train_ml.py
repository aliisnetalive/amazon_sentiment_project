from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from imblearn.over_sampling import SMOTE
import joblib

class ModelTrainer:
    def __init__(self):
        # Increased max_iter for linear models to ensure they converge during complex tuning
        self.models = {
            'Logistic Regression': LogisticRegression(max_iter=2000),
            'SVM': LinearSVC(max_iter=2000, dual=False), 
            'KNN': KNeighborsClassifier(),
            'Decision Tree': DecisionTreeClassifier(),
            'Random Forest': RandomForestClassifier(),
            'AdaBoost': AdaBoostClassifier()
        }
        self.best_models = {}
        
        # 1. Setup Cross-Validation
        # 5 Folds, stratified to ensure each fold has the exact same ratio of positive/negative reviews
        self.cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    def apply_smote(self, X_train, y_train):
        print("Applying SMOTE to handle class imbalance...")
        smote = SMOTE(random_state=42)
        X_res, y_res = smote.fit_resample(X_train, y_train)
        return X_res, y_res

    def train_and_tune(self, X_train, y_train):
        # 2. Comprehensive Hyperparameter Grids for ALL models
        param_grids = {
            'Logistic Regression': {
                'C': [0.01, 0.1, 1.0, 10.0, 100.0],
                'class_weight': [None, 'balanced']
            },
            'SVM': {
                'C': [0.01, 0.1, 1.0, 10.0],
                'class_weight': [None, 'balanced']
            },
            'KNN': {
                'n_neighbors': [3, 5, 7, 9, 15],
                'weights': ['uniform', 'distance'],
                'p': [1, 2] # 1: Manhattan distance, 2: Euclidean
            },
            'Decision Tree': {
                'max_depth': [10, 20, 50, None],
                'min_samples_split': [2, 5, 10],
                'criterion': ['gini', 'entropy']
            },
            'Random Forest': {
                'n_estimators': [50, 100, 200],
                'max_depth': [20, 50, None],
                'min_samples_split': [2, 5, 10],
                'class_weight': ['balanced', 'balanced_subsample', None]
            },
            'AdaBoost': {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.1, 1.0, 1.5]
            }
        }

        for name, model in self.models.items():
            print(f"\n--- Tuning {name} with 5-Fold CV ---")
            
            # 3. Apply RandomizedSearchCV to all models
            # n_iter=10 means it will test 10 random combinations from the grid per model
            # This keeps Colab execution time reasonable while finding great params
            search = RandomizedSearchCV(
                estimator=model,
                param_distributions=param_grids[name],
                n_iter=10, 
                cv=self.cv_strategy,
                scoring='accuracy', # Optimizing specifically for Accuracy
                n_jobs=-1,          # Use all available CPU cores to speed it up
                random_state=42,
                verbose=1           # Prints progress updates
            )
            
            # Fit the search to find the best model configuration
            search.fit(X_train, y_train)
            
            # Store the winning model
            self.best_models[name] = search.best_estimator_
            
            print(f"Best parameters found: {search.best_params_}")
            print(f"Best Cross-Validation Accuracy: {search.best_score_:.4f}")

    def save_model(self, model_name, path):
        joblib.dump(self.best_models[model_name], path)