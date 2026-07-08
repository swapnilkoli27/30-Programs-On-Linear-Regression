"""
Program 04: E-commerce Sales Revenue Prediction using Linear Regression
Topic Description: Predicts daily e-commerce revenue based on marketing ad spend.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Set style for premium visualizations
sns.set_theme(style="darkgrid", palette="muted")
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']

def main():
    print("=" * 80)
    print(" PROGRAM 04: E-commerce Sales Revenue PREDICTION USING LINEAR REGRESSION ")
    print("=" * 80)
    
    # 1. Load or Generate Dataset
    dataset_path = os.path.join('datasets', 'prog_04_ecommerce_sales.csv')
    if not os.path.exists(dataset_path):
        print(f"Dataset not found at {dataset_path}. Generating demo dataset...")
        os.makedirs('datasets', exist_ok=True)
        np.random.seed(42)
        n_samples = 300
        data_dict = {}
        data_dict['ad_spend_usd'] = np.random.uniform(50, 1000, n_samples)
        data_dict['sales_revenue_usd'] = 500.0 + 8.5 * data_dict['ad_spend_usd'] + np.random.normal(0, 400.0, n_samples)
        df_gen = pd.DataFrame(data_dict)
        df_gen.to_csv(dataset_path, index=False)
        print(f"Demo dataset created and saved to {dataset_path}.")
    
    # Load dataset using pandas
    print(f"Loading dataset from {dataset_path}...")
    df = pd.read_csv(dataset_path)
    
    print("\nDataset Summary (First 5 Rows):")
    print(df.head().to_string(index=False))
    print(f"\nTotal Samples: {len(df)}")
    
    # 2. Extract features (X) and target (y)
    features = ['ad_spend_usd']
    X = df[features]
    y = df['sales_revenue_usd']
    
    # 3. Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 4. Train Linear Regression Model
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # 5. Output model coefficients
    print("\nModel Parameters & Trained Coefficients:")
    print(f"  Intercept (Base Constant): {model.intercept_:.4f}")
    for col, coef in zip(features, model.coef_):
        print(f"  Coefficient for '{col}': {coef:.4f}")
        
    # 6. Predict on Test Set and Evaluate
    y_pred = model.predict(X_test)
    
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print("\nModel Evaluation Metrics:")
    print(f"  Mean Squared Error (MSE)      : {mse:.4f}")
    print(f"  Mean Absolute Error (MAE)      : {mae:.4f}")
    print(f"  R-squared Score (R2)          : {r2:.4f}")
    
    # 7. Create and Save Visualization Plot
    os.makedirs('plots', exist_ok=True)
    plot_path = os.path.join('plots', 'prog_04_ecommerce_sales.png')
    
    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
    # Scatter plot with fitted regression line (1D feature model)
    sns.scatterplot(data=df, x='ad_spend_usd', y='sales_revenue_usd', color='#2A6F97', alpha=0.7, label='Actual Data', ax=ax)
    
    # Calculate fit line across range
    x_range = np.linspace(df['ad_spend_usd'].min(), df['ad_spend_usd'].max(), 100).reshape(-1, 1)
    y_range_pred = model.predict(x_range)
    ax.plot(x_range, y_range_pred, color='#D90429', linewidth=2.5, label='Fitted Regression Line')
    
    ax.set_title('E-commerce Sales Revenue Regression Model', fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel('Ad Spend Usd (Daily advertising spend in USD)', fontsize=12)
    ax.set_ylabel('Daily Revenue ($)', fontsize=12)
    ax.legend(frameon=True, facecolor='white', edgecolor='none')
    
    # Annotate metrics
    ax.text(0.05, 0.90, f'$R^2$ = {r2:.4f}\nMSE = {mse:.2f}', transform=ax.transAxes, 
            fontsize=11, fontweight='bold', bbox=dict(boxstyle="round,pad=0.3", fc="#EAEAEA", ec="none", alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()
    print(f"\nVisualization saved to: {plot_path}")
    
    # 8. Example Prediction for a custom record
    print("\nCustom Prediction Example:")
    custom_data = pd.DataFrame({'ad_spend_usd': [250.0]})
    custom_pred = model.predict(custom_data)[0]
    print("Making prediction for custom input:")
    print("  ad_spend_usd: 250.0")
    print(f"Predicted Daily Revenue ($): {custom_pred:.4f}")

if __name__ == "__main__":
    main()
