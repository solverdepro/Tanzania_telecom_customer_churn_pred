# Tanzanian Telecom Prepaid Subscriber Churn Prediction

## Project Overview
Unlike Western markets that rely heavily on monthly postpaid contracts, the East African telecommunications landscape—and Tanzania in particular—is dominated by **prepaid subscriptions (recharging airtime and purchasing daily, weekly, or monthly "bando" bundles)**. 

In a prepaid market, customer acquisition is fluid, and subscribers frequently swap SIM cards to chase promotions. "Churn" is not defined by contract termination, but rather by **inactivity** (the 30-day or 90-day active rule). This project predicts subscriber churn across major Tanzanian mobile network operators (MNOs): **Vodacom**, **Tigo**, **Airtel**, **Halotel**, and **TTCL**.

## Dataset
The dataset contains 5,000 subscriber profiles with the following attributes:
* **MNO Identity**: `Provider` (Vodacom, Tigo, Airtel, Halotel, TTCL)
* **Demographics**: `SubscriberID`, `Gender`, `Region` (Dar es Salaam, Mwanza, Arusha, Dodoma, etc.)
* **Account Info**: `TenureMonths`, `BundleType` (Daily, Weekly, Monthly, PAYG), `MobileMoney` (M-Pesa, Tigo Pesa, Airtel Money, Halopesa, T-Pesa, None)
* **Financial Metrics**: `AverageWeeklySpendTZS`, `MonthlySpendTZS` (expressed in Tanzanian Shillings)
* **Usage Metrics**: `DataUsageGB`, `VoiceMinutes`, `LastRechargeDays` (days since last airtime top-up)
* **Customer Care**: `Complaints6M`
* **Target Variable**: `Churn` (1 if inactive for >30 days, 0 if active)

### Advanced Data Imputation
During initial data inspection, we found 12 records with missing `MonthlySpendTZS`. Rather than performing a generic median imputation, we applied a localized domain-specific calculation:
$$\text{MonthlySpendTZS} = \text{AverageWeeklySpendTZS} \times 4.33$$
This maintains the physical relationship between weekly bundle expenditures and monthly accumulated spend, preventing statistical noise insertion.

## Methodology
1. **Exploratory Data Analysis (EDA)**: Visualizing churn distribution, churn rate by mobile money linkage (M-Pesa/Tigo Pesa acts as a major lock-in effect), and tenure.
2. **Preprocessing Pipeline**: 
   * Numerical columns (`TenureMonths`, `AverageWeeklySpendTZS`, `MonthlySpendTZS`, `DataUsageGB`, `VoiceMinutes`, `LastRechargeDays`, `Complaints6M`) were scaled using `StandardScaler`.
   * Categorical columns were one-hot encoded using `OneHotEncoder`, dropping the first class to prevent multi-collinearity.
3. **Machine Learning Classifiers**: 
   * **Random Forest Classifier**: Configured with class weights to mitigate prepaid class imbalance.
   * **HistGradientBoosting Classifier**: A high-performance gradient boosting tree model natively integrated into scikit-learn.

## Model Performance
Both models were evaluated on an independent 20% validation set:

| Model | ROC-AUC Score | Precision (Class 1) | Recall (Class 1) | F1-Score (Class 1) |
|---|---|---|---|---|
| **Random Forest** | 0.9080 | 0.81 | 0.89 | 0.85 |
| **HistGradientBoosting** | 0.9022 | 0.82 | 0.86 | 0.84 |

*Note: The high ROC-AUC (0.90+) indicates that features like `LastRechargeDays` and `MobileMoney` are extremely strong predictors of inactivity in prepaid ecosystems.*

### Feature Importances
According to the Random Forest model, the top drivers of customer churn in Tanzania are:
1. **Last Recharge Days**: Subscribers who haven't topped up their airtime in >15 days have an exponentially higher probability of churning.
2. **Mobile Money (None)**: Customers who do not use mobile money wallets associated with their SIM card (M-Pesa, Tigo Pesa, etc.) show very low brand stickiness and high churn rates.
3. **Tenure Months**: New subscribers (under 6 months) are highly volatile, switching SIM cards to exploit competitor welcome bundles.

## Key Plots
The analysis code generates and saves visual assets in the `plots/` directory:
* [`churn_by_provider.png`](./plots/churn_by_provider.png) - Churn rates compared across Vodacom, Tigo, Airtel, Halotel, and TTCL.
* [`churn_by_mobile_money.png`](./plots/churn_by_mobile_money.png) - Showcases the locking effect of M-Pesa, Tigo Pesa, Airtel Money, and Halopesa.
* [`last_recharge_vs_churn.png`](./plots/last_recharge_vs_churn.png) - Boxplot showing how inactivity (in days) maps to churn.
* [`feature_importances.png`](./plots/feature_importances.png) - Top features driving prepaid churn predictions.

## Running the Project Standalone
You can run this project completely standalone:
```bash
# 1. Navigate to the project directory
cd customer_churn_prediction

# 2. Run the analysis (automatically generates the data if not present)
python run_analysis.py
```
This will run the model pipeline, print performance metrics, and save all visualizations to the `plots/` directory.

## Business Insights & Actions
* **Mobile Money Adoption**: Actively cross-sell mobile money wallets (e.g., incentivize M-Pesa registration with free 500MB data bundles). Mobile money utility is a powerful customer lock-in mechanism.
* **Auto-Renewal & Micro-Bundles**: Target subscribers whose bundles are expiring with SMS-based micro-bundle promotions or auto-renewal discounts via USSD menus (e.g., *149*01#) to reduce `LastRechargeDays`.
* **Low-Tenure Engagement**: Offer loyalty bonuses for subscribers reaching their 3-month and 6-month milestones to combat welcome-bundle hopping.
