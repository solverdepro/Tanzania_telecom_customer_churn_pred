import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import classification_report, roc_auc_score

# Set style
sns.set_theme(style="whitegrid")
os.makedirs("plots", exist_ok=True)

# Generate data if not present
if not os.path.exists("data/customer_churn.csv"):
    from generate_data import generate_data
    generate_data()

print("Loading Tanzanian telecom subscriber dataset...")
df = pd.read_csv("data/customer_churn.csv")

# Domain-specific imputation:
# For prepaid subscribers with missing MonthlySpendTZS, we estimate it from their AverageWeeklySpendTZS.
missing_mask = df['MonthlySpendTZS'].isnull()
df.loc[missing_mask, 'MonthlySpendTZS'] = np.round(df.loc[missing_mask, 'AverageWeeklySpendTZS'] * 4.33, -2)

# Plot 1: Churn rate by Telecom Provider
plt.figure(figsize=(8, 5))
provider_churn = df.groupby('Provider')['Churn'].mean().reset_index()
provider_churn['ChurnPercent'] = provider_churn['Churn'] * 100
sns.barplot(x="Provider", y="ChurnPercent", hue="Provider", data=provider_churn, palette="Set1", legend=False)
plt.title("Churn Rate (%) by Tanzanian Telecom Provider")
plt.ylabel("Churn Rate (%)")
plt.xlabel("Provider")
plt.savefig("plots/churn_by_provider.png", dpi=150, bbox_inches='tight')
plt.close()

# Plot 2: Churn rate by Mobile Money Linkage
plt.figure(figsize=(10, 5))
momo_churn = df.groupby('MobileMoney')['Churn'].mean().reset_index()
momo_churn['ChurnPercent'] = momo_churn['Churn'] * 100
sns.barplot(x="MobileMoney", y="ChurnPercent", hue="MobileMoney", data=momo_churn, palette="viridis", legend=False)
plt.title("Churn Rate (%) by Mobile Money Ecosystem Linkage")
plt.ylabel("Churn Rate (%)")
plt.xlabel("Mobile Money Wallet")
plt.savefig("plots/churn_by_mobile_money.png", dpi=150, bbox_inches='tight')
plt.close()

# Plot 3: Last Recharge Days vs Churn
plt.figure(figsize=(8, 5))
sns.boxplot(x="Churn", y="LastRechargeDays", hue="Churn", data=df, palette="coolwarm", legend=False)
plt.title("Days Since Last Recharge by Churn Status")
plt.ylabel("Days Since Last Recharge")
plt.xlabel("Churn Status (0 = Active, 1 = Inactive/Churned)")
plt.savefig("plots/last_recharge_vs_churn.png", dpi=150, bbox_inches='tight')
plt.close()

# Prep pipeline
X = df.drop(columns=["SubscriberID", "Churn"])
y = df["Churn"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

num_cols = ["TenureMonths", "AverageWeeklySpendTZS", "MonthlySpendTZS", "DataUsageGB", "VoiceMinutes", "LastRechargeDays", "Complaints6M"]
cat_cols = ["Provider", "Gender", "Region", "BundleType", "MobileMoney"]

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', drop='first'), cat_cols)
    ])

# Random Forest
rf = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(random_state=42, class_weight='balanced', n_estimators=150, max_depth=8))
])
rf.fit(X_train, y_train)
rf_preds = rf.predict(X_test)
rf_probs = rf.predict_proba(X_test)[:, 1]

print("=== Random Forest Performance (Tanzanian Prepaid Model) ===")
print(classification_report(y_test, rf_preds))
print("ROC AUC Score:", round(roc_auc_score(y_test, rf_probs), 4))

# HistGradientBoosting
hgb = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', HistGradientBoostingClassifier(random_state=42, max_iter=100, learning_rate=0.08, max_depth=5))
])
hgb.fit(X_train, y_train)
hgb_preds = hgb.predict(X_test)
hgb_probs = hgb.predict_proba(X_test)[:, 1]

print("\n=== HistGradientBoosting Performance (Tanzanian Prepaid Model) ===")
print(classification_report(y_test, hgb_preds))
print("ROC AUC Score:", round(roc_auc_score(y_test, hgb_probs), 4))

# Feature Importance
ohe_features = list(rf.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(cat_cols))
feature_names = num_cols + ohe_features
importances = rf.named_steps['classifier'].feature_importances_
indices = np.argsort(importances)[::-1]

plt.figure(figsize=(10, 6))
sns.barplot(x=importances[indices[:10]], y=np.array(feature_names)[indices[:10]], hue=np.array(feature_names)[indices[:10]], palette="mako", legend=False)
plt.title("Top 10 Feature Importances (Tanzanian Telecom Churn)")
plt.xlabel("Importance Score")
plt.savefig("plots/feature_importances.png", dpi=150, bbox_inches='tight')
plt.close()

print("\nAnalysis completed successfully! Custom Tanzanian telecom plots saved in plots/")
