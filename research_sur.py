import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import numpy as np

# --------------------------------------
# 1. LOAD AND CLEAN DATA
# --------------------------------------
df = pd.read_excel(r"C:\Users\Naren\Desktop\StoresData.xlsx")

df.columns = df.columns.str.strip().str.replace(" ", "_").str.title()
print("Cleaned Columns:", df.columns.tolist())

# --------------------------------------
# 2. ORIGINAL 4 PLOTS (YOUR CODE)
# --------------------------------------
fig, axs = plt.subplots(2, 2, figsize=(14, 10))
fig.tight_layout(pad=5.0)

# Plot 1
df.groupby('Store_No.')['Sales_$M'].sum().sort_values().plot(
    kind='barh', color='skyblue', ax=axs[0, 0])
axs[0, 0].set_title('Total Sales by Store')
axs[0, 0].set_xlabel('Sales ($M)')

# Plot 2
df.groupby('Store_No.')['Wages_$M'].sum().sort_values().plot(
    kind='bar', color='lightgreen', ax=axs[0, 1])
axs[0, 1].set_title('Total Wages by Store')
axs[0, 1].set_ylabel('Wages ($M)')

# Plot 3
sns.histplot(df['Grossprofit'], bins=30, kde=True, ax=axs[1, 0], color='coral')
axs[1, 0].set_title('Gross Profit Distribution')

# Plot 4
sns.scatterplot(x='Age_(Yrs)', y='Sales_$M', data=df, ax=axs[1, 1], color='purple')
axs[1, 1].set_title('Store Age vs. Sales')
axs[1, 1].set_xlabel('Age (Years)')
axs[1, 1].set_ylabel('Sales ($M)')

plt.show()

# --------------------------------------
# 3. ML MODEL: PREDICT SALES
# --------------------------------------
X = df[['Age_(Yrs)', 'Wages_$M', 'Grossprofit']]
y = df['Sales_$M']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# --------------------------------------
# 4. MODEL EFFICIENCY
# --------------------------------------
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("\nMODEL EFFICIENCY")
print("---------------------")
print("R² Score =", round(r2, 4))
print("MAE =", round(mae, 4))
print("RMSE =", round(rmse, 4))

# Create results table
results = pd.DataFrame({
    'Actual_Sales': y_test.values,
    'Predicted_Sales': y_pred,
    'Error': y_test.values - y_pred
})
print("\nPrediction Results:\n")
print(results)

# --------------------------------------
# 5. PREDICTION PLOTS
# --------------------------------------

# Plot A: Actual vs Predicted
plt.figure(figsize=(7, 6))
plt.scatter(y_test, y_pred)
plt.plot([y.min(), y.max()], [y.min(), y.max()])
plt.xlabel("Actual Sales ($M)")
plt.ylabel("Predicted Sales ($M)")
plt.title("Actual vs Predicted Sales")
plt.tight_layout()
plt.show()

# Plot B: Residual Plot
plt.figure(figsize=(7, 6))
plt.scatter(y_pred, results['Error'])
plt.axhline(0, color='red')
plt.xlabel("Predicted Sales ($M)")
plt.ylabel("Error")
plt.title("Residuals (Prediction Errors)")
plt.tight_layout()
plt.show()

# Plot C: Error Distribution
plt.figure(figsize=(7, 6))
plt.hist(results['Error'], bins=20, edgecolor='black')
plt.title("Histogram of Prediction Errors")
plt.xlabel("Error")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# Plot D: Line Plot (Actual vs Predicted Sorted)
sorted_res = results.sort_values(by="Actual_Sales")
plt.figure(figsize=(10, 6))
plt.plot(sorted_res['Actual_Sales'].values, label='Actual', linewidth=3)
plt.plot(sorted_res['Predicted_Sales'].values, label='Predicted', linestyle='--')
plt.xlabel("Samples")
plt.ylabel("Sales ($M)")
plt.title("Actual vs Predicted (Line Plot)")
plt.legend()
plt.tight_layout()
plt.show()
