import pandas as pd
import numpy as np
import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

def create_dirs():
    os.makedirs("models", exist_ok=True)
    os.makedirs("plots", exist_ok=True)

def generate_eda_plots(df):
    # 1. Loan approval distribution
    plt.figure(figsize=(6, 4))
    sns.countplot(x='Loan_Status', data=df, palette='Set2')
    plt.title('Loan Status Distribution')
    plt.savefig('plots/loan_status_distribution.png', bbox_inches='tight')
    plt.close()
    
    # 2. Credit History vs Loan Status
    plt.figure(figsize=(6, 4))
    sns.countplot(x='Credit_History', hue='Loan_Status', data=df, palette='Set1')
    plt.title('Credit History vs Loan Status')
    plt.savefig('plots/credit_history_vs_status.png', bbox_inches='tight')
    plt.close()
    
    # 3. Applicant Income distribution
    plt.figure(figsize=(8, 5))
    sns.histplot(df['ApplicantIncome'], bins=30, kde=True, color='blue')
    plt.title('Applicant Income Distribution')
    plt.savefig('plots/income_distribution.png', bbox_inches='tight')
    plt.close()
    
    # 4. Loan Amount distribution
    plt.figure(figsize=(8, 5))
    sns.histplot(df['LoanAmount'], bins=30, kde=True, color='green')
    plt.title('Loan Amount Distribution')
    plt.savefig('plots/loan_amount_distribution.png', bbox_inches='tight')
    plt.close()

def main():
    print("Initializing training pipeline...")
    create_dirs()
    
    # Load dataset
    data_path = "data/loan_data.csv"
    if not os.path.exists(data_path):
        print(f"Dataset not found at {data_path}. Please run dataset_generator.py first.")
        return
        
    df = pd.read_csv(data_path)
    print(f"Dataset loaded successfully with shape: {df.shape}")
    
    # Generate EDA plots
    print("Generating EDA plots...")
    generate_eda_plots(df)
    
    # Define features and target
    # Drop Loan_ID as it's not a predictor
    X = df.drop(columns=['Loan_ID', 'Loan_Status'])
    y = df['Loan_Status'].map({'Y': 1, 'N': 0})
    
    # Identify numerical and categorical columns
    numeric_features = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term', 'Credit_History']
    categorical_features = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 'Property_Area']
    
    # Create preprocessing pipelines
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])
        
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Fit the preprocessor
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    
    # Save the preprocessing pipeline
    joblib.dump(preprocessor, 'models/preprocessing_pipeline.pkl')
    print("Preprocessing pipeline saved.")
    
    # Define models
    models = {
        'Logistic Regression': LogisticRegression(random_state=42),
        'Decision Tree': DecisionTreeClassifier(random_state=42),
        'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100),
        'Naive Bayes': GaussianNB(),
        'SVM': SVC(random_state=42, probability=True)
    }
    
    # Train and evaluate models
    results = []
    best_f1 = 0
    best_model_name = ""
    best_model = None
    
    # Since GaussianNB requires dense arrays and ColumnTransformer might output sparse depending on categorical features
    # we'll convert to dense if necessary for GaussianNB
    is_sparse = hasattr(X_train_processed, "toarray")
    
    for name, model in models.items():
        if name == 'Naive Bayes' and is_sparse:
            X_train_to_fit = X_train_processed.toarray()
            X_test_to_predict = X_test_processed.toarray()
        else:
            X_train_to_fit = X_train_processed
            X_test_to_predict = X_test_processed
            
        model.fit(X_train_to_fit, y_train)
        y_pred = model.predict(X_test_to_predict)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        
        results.append({
            'Model': name,
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1-Score': f1
        })
        
        if f1 > best_f1:
            best_f1 = f1
            best_model_name = name
            best_model = model
            
    # Create results dataframe
    results_df = pd.DataFrame(results)
    
    print("\nModel Comparison Table:")
    print(results_df.to_string(index=False))
    print(f"\nBest Model: {best_model_name} with F1-Score: {best_f1:.4f}")
    
    # Save best model
    joblib.dump(best_model, 'models/best_model.pkl')
    # Save the name for app display
    with open('models/best_model_name.txt', 'w') as f:
        f.write(best_model_name)
    print(f"Best model '{best_model_name}' saved to models/best_model.pkl")
    
    # Plot model comparison
    plt.figure(figsize=(10, 6))
    sns.barplot(x='Model', y='F1-Score', data=results_df, palette='viridis')
    plt.title('Model Comparison based on F1-Score')
    plt.ylim(0, 1)
    plt.xticks(rotation=45)
    for index, row in results_df.iterrows():
        plt.text(index, row['F1-Score'] + 0.02, f"{row['F1-Score']:.3f}", color='black', ha="center")
    plt.savefig('plots/model_comparison.png', bbox_inches='tight')
    plt.close()
    
    # Confusion Matrix for best model
    if best_model_name == 'Naive Bayes' and is_sparse:
        y_pred_best = best_model.predict(X_test_processed.toarray())
    else:
        y_pred_best = best_model.predict(X_test_processed)
        
    cm = confusion_matrix(y_test, y_pred_best)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Rejected', 'Approved'], yticklabels=['Rejected', 'Approved'])
    plt.title(f'Confusion Matrix - {best_model_name}')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.savefig('plots/confusion_matrix.png', bbox_inches='tight')
    plt.close()
    
    print("All plots generated and saved successfully.")

if __name__ == "__main__":
    main()
