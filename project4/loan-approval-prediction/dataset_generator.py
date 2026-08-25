import pandas as pd
import numpy as np
import os
import random

def generate_loan_data(num_records=1500, output_path="data/loan_data.csv"):
    np.random.seed(42)
    random.seed(42)

    data = []
    
    for i in range(num_records):
        loan_id = f"LP00{1000 + i}"
        gender = random.choice(["Male", "Female"])
        married = random.choice(["Yes", "No"])
        
        # Dependents
        dependents = random.choices(["0", "1", "2", "3+"], weights=[0.55, 0.15, 0.15, 0.15])[0]
        
        education = random.choice(["Graduate", "Not Graduate"])
        self_employed = random.choice(["Yes", "No"])
        
        # Income generation
        if education == "Graduate":
            applicant_income = int(np.random.normal(6000, 2000))
        else:
            applicant_income = int(np.random.normal(3500, 1500))
            
        applicant_income = max(1500, applicant_income) # Minimum income limit
        
        # Coapplicant Income
        has_coapplicant = random.random() > 0.5
        if has_coapplicant:
            coapplicant_income = int(np.random.normal(2500, 1500))
            coapplicant_income = max(0, coapplicant_income)
        else:
            coapplicant_income = 0
            
        # Loan Amount
        total_income = applicant_income + coapplicant_income
        loan_amount = int(total_income * random.uniform(0.015, 0.035))
        loan_amount = max(50, min(700, loan_amount))
        
        # Loan Amount Term
        loan_amount_term = random.choices([120, 180, 240, 300, 360, 480], weights=[0.05, 0.05, 0.1, 0.1, 0.6, 0.1])[0]
        
        # Property Area
        property_area = random.choice(["Urban", "Rural", "Semiurban"])
        
        # Logic to determine Credit History and Loan Status realistically
        # Score calculation for status
        score = 0
        
        # Credit history is the most important factor
        if total_income > 6000 and random.random() > 0.1:
            credit_history = 1.0
        elif random.random() > 0.3:
            credit_history = 1.0
        else:
            credit_history = 0.0
            
        if credit_history == 1.0:
            score += 50
        else:
            score -= 50
            
        # Income vs Loan factor
        emi_estimate = loan_amount * 1000 / loan_amount_term
        if emi_estimate < (total_income * 0.3):
            score += 20
        elif emi_estimate > (total_income * 0.5):
            score -= 20
            
        if education == "Graduate":
            score += 10
            
        if property_area == "Semiurban":
            score += 5 # Historically slightly higher approval
            
        if married == "Yes":
            score += 5
            
        # Add some randomness
        score += random.uniform(-15, 15)
        
        # Final decision
        if score > 30:
            loan_status = "Y"
        else:
            loan_status = "N"
            
        data.append({
            "Loan_ID": loan_id,
            "Gender": gender,
            "Married": married,
            "Dependents": dependents,
            "Education": education,
            "Self_Employed": self_employed,
            "ApplicantIncome": applicant_income,
            "CoapplicantIncome": coapplicant_income,
            "LoanAmount": loan_amount,
            "Loan_Amount_Term": loan_amount_term,
            "Credit_History": credit_history,
            "Property_Area": property_area,
            "Loan_Status": loan_status
        })
        
    df = pd.DataFrame(data)
    
    # Introduce a few realistic missing values (around 2-5%) to simulate real data
    for col in ["Gender", "Married", "Dependents", "Self_Employed", "LoanAmount", "Loan_Amount_Term", "Credit_History"]:
        mask = np.random.rand(len(df)) < 0.03
        df.loc[mask, col] = np.nan
        
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Dataset successfully generated with {len(df)} records and saved to {output_path}")
    
    # Print value counts to verify distribution
    print("\nTarget Distribution:")
    print(df['Loan_Status'].value_counts(normalize=True))

if __name__ == "__main__":
    generate_loan_data()
