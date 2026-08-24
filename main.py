import numpy as np

data = np.loadtxt("Salary.csv", delimiter=",", skiprows=1)
years_experience = data[:, 0]
salary = data[:, 1]
features = np.column_stack((years_experience, np.ones(years_experience.shape)))
slope, intercept = np.linalg.lstsq(features, salary, rcond=None)[0]
predicted_salary = features @ np.array([slope, intercept])
residual_sum_of_squares = np.sum((salary - predicted_salary) ** 2)
total_sum_of_squares = np.sum((salary - np.mean(salary)) ** 2)
r_squared = 1 - residual_sum_of_squares / total_sum_of_squares

experience_to_predict = 5.0
estimated_salary = slope * experience_to_predict + intercept

print(f"Rows loaded: {data.shape[0]}")
print(f"Average salary: ${np.mean(salary):,.2f}")
print(f"Estimated salary for {experience_to_predict:g} years: ${estimated_salary:,.2f}")   