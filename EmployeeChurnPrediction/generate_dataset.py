"""
Generate a synthetic employee_attrition.csv that matches the IBM HR Analytics schema.
Run this once: python generate_dataset.py
"""

import pandas as pd
import numpy as np

np.random.seed(42)
n = 1470

data = {
    'Age': np.random.randint(18, 60, n),
    'Attrition': np.random.choice(['Yes', 'No'], n, p=[0.16, 0.84]),
    'BusinessTravel': np.random.choice(['Travel_Rarely', 'Travel_Frequently', 'Non-Travel'], n, p=[0.71, 0.19, 0.10]),
    'DailyRate': np.random.randint(100, 1500, n),
    'Department': np.random.choice(['Sales', 'Research & Development', 'Human Resources'], n, p=[0.30, 0.60, 0.10]),
    'DistanceFromHome': np.random.randint(1, 30, n),
    'Education': np.random.randint(1, 5, n),
    'EducationField': np.random.choice(['Life Sciences', 'Medical', 'Marketing', 'Technical Degree', 'Human Resources', 'Other'], n),
    'EmployeeCount': np.ones(n, dtype=int),
    'EmployeeNumber': np.arange(1, n + 1),
    'EnvironmentSatisfaction': np.random.randint(1, 5, n),
    'Gender': np.random.choice(['Male', 'Female'], n),
    'HourlyRate': np.random.randint(30, 100, n),
    'JobInvolvement': np.random.randint(1, 5, n),
    'JobLevel': np.random.randint(1, 6, n),
    'JobRole': np.random.choice(['Sales Executive', 'Research Scientist', 'Laboratory Technician',
                                  'Manufacturing Director', 'Healthcare Representative',
                                  'Manager', 'Sales Representative', 'Research Director',
                                  'Human Resources'], n),
    'JobSatisfaction': np.random.randint(1, 5, n),
    'MaritalStatus': np.random.choice(['Single', 'Married', 'Divorced'], n),
    'MonthlyIncome': np.random.randint(1000, 20000, n),
    'MonthlyRate': np.random.randint(2000, 27000, n),
    'NumCompaniesWorked': np.random.randint(0, 10, n),
    'Over18': np.full(n, 'Y'),
    'OverTime': np.random.choice(['Yes', 'No'], n, p=[0.28, 0.72]),
    'PercentSalaryHike': np.random.randint(11, 25, n),
    'PerformanceRating': np.random.choice([3, 4], n, p=[0.85, 0.15]),
    'RelationshipSatisfaction': np.random.randint(1, 5, n),
    'StandardHours': np.full(n, 80, dtype=int),
    'StockOptionLevel': np.random.randint(0, 4, n),
    'TotalWorkingYears': np.random.randint(0, 40, n),
    'TrainingTimesLastYear': np.random.randint(0, 7, n),
    'WorkLifeBalance': np.random.randint(1, 5, n),
    'YearsAtCompany': np.random.randint(0, 40, n),
    'YearsInCurrentRole': np.random.randint(0, 18, n),
    'YearsSinceLastPromotion': np.random.randint(0, 15, n),
    'YearsWithCurrManager': np.random.randint(0, 17, n),
}

df = pd.DataFrame(data)
df.to_csv("employee_attrition.csv", index=False)
print(f"✅ Generated employee_attrition.csv with {len(df)} rows")
print(f"   Attrition rate: {(df['Attrition'] == 'Yes').mean():.1%}")
