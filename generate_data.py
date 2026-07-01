import os
import numpy as np
import pandas as pd

def generate_data():
    os.makedirs("data", exist_ok=True)
    np.random.seed(42)
    n_subscribers = 5000

    subscriber_ids = [f"TZ-SIM-{i:05d}" for i in range(1, n_subscribers + 1)]
    
    # Tanzanian Providers
    providers = np.random.choice(
        ["Vodacom", "Tigo", "Airtel", "Halotel", "TTCL"],
        size=n_subscribers,
        p=[0.35, 0.28, 0.22, 0.11, 0.04]  # Estimated market share
    )
    
    genders = np.random.choice(["Female", "Male"], size=n_subscribers)
    regions = np.random.choice(
        ["Dar es Salaam", "Mwanza", "Arusha", "Dodoma", "Mbeya", "Morogoro", "Zanzibar"],
        size=n_subscribers,
        p=[0.40, 0.15, 0.12, 0.10, 0.08, 0.08, 0.07]
    )
    
    tenure_months = np.random.randint(1, 60, size=n_subscribers)
    
    # Bundle type preferences
    bundle_types = np.random.choice(
        ["Daily", "Weekly", "Monthly", "PAYG"],
        size=n_subscribers,
        p=[0.30, 0.50, 0.15, 0.05]
    )
    
    # Mobile Money Integration (M-Pesa, Tigo Pesa, Airtel Money, Halopesa, None)
    mobile_money = []
    for provider in providers:
        if provider == "Vodacom":
            mobile_money.append(np.random.choice(["M-Pesa", "None"], p=[0.85, 0.15]))
        elif provider == "Tigo":
            mobile_money.append(np.random.choice(["Tigo Pesa", "None"], p=[0.80, 0.20]))
        elif provider == "Airtel":
            mobile_money.append(np.random.choice(["Airtel Money", "None"], p=[0.75, 0.25]))
        elif provider == "Halotel":
            mobile_money.append(np.random.choice(["Halopesa", "None"], p=[0.70, 0.30]))
        else: # TTCL
            mobile_money.append(np.random.choice(["T-Pesa", "None"], p=[0.50, 0.50]))

    # Average Weekly Bundle Spend in TZS (Tanzanian Shillings)
    weekly_spend = []
    for b_type in bundle_types:
        if b_type == "Daily":
            weekly_spend.append(np.random.uniform(3500.0, 7000.0))  # ~500 to 1000 TZS per day
        elif b_type == "Weekly":
            weekly_spend.append(np.random.uniform(5000.0, 15000.0)) # ~5k to 15k per week
        elif b_type == "Monthly":
            weekly_spend.append(np.random.uniform(15000.0, 35000.0)) # monthly spent divided by 4
        else: # PAYG
            weekly_spend.append(np.random.uniform(1000.0, 5000.0))
            
    weekly_spend = np.round(weekly_spend, -2) # Round to nearest 100 TZS

    # Monthly spend (calculated with some noise)
    monthly_spend = np.round(weekly_spend * 4.33 * np.random.uniform(0.95, 1.05, size=n_subscribers), -2)
    
    # Introduce missing values in MonthlySpendTZS for domain-specific imputation
    missing_indices = np.random.choice(range(n_subscribers), size=12, replace=False)
    monthly_spend_list = list(monthly_spend)
    for idx in missing_indices:
        monthly_spend_list[idx] = np.nan

    # Service usages
    data_usage_gb = []
    voice_minutes = []
    for b_type in bundle_types:
        if b_type == "Monthly":
            data_usage_gb.append(np.random.uniform(10.0, 40.0))
            voice_minutes.append(np.random.randint(200, 1000))
        elif b_type == "Weekly":
            data_usage_gb.append(np.random.uniform(2.0, 10.0))
            voice_minutes.append(np.random.randint(50, 400))
        elif b_type == "Daily":
            data_usage_gb.append(np.random.uniform(0.5, 3.0))
            voice_minutes.append(np.random.randint(10, 150))
        else: # PAYG
            data_usage_gb.append(np.random.uniform(0.05, 1.0))
            voice_minutes.append(np.random.randint(1, 50))
            
    data_usage_gb = np.round(data_usage_gb, 2)

    # Days since last airtime recharge (prepaid metric)
    last_recharge_days = []
    for b_type in bundle_types:
        if b_type == "Daily":
            last_recharge_days.append(np.random.randint(0, 4))
        elif b_type == "Weekly":
            last_recharge_days.append(np.random.randint(0, 10))
        elif b_type == "Monthly":
            last_recharge_days.append(np.random.randint(0, 30))
        else: # PAYG
            last_recharge_days.append(np.random.randint(0, 60))

    complaints_6m = np.random.choice([0, 1, 2, 3], size=n_subscribers, p=[0.75, 0.15, 0.07, 0.03])
    
    # Churn probability based on prepaid factors:
    # 1. Long time since last recharge (huge indicator in prepaid)
    # 2. No Mobile Money link (mobile money locking customers in ecosystem)
    # 3. Frequent complaints (network issues)
    # 4. Low tenure (new subscribers changing SIM cards frequently for offers)
    # 5. Low weekly spend (less committed)
    churn_prob = np.zeros(n_subscribers) + 0.05
    for i in range(n_subscribers):
        if last_recharge_days[i] > 30:
            churn_prob[i] += 0.50
        elif last_recharge_days[i] > 15:
            churn_prob[i] += 0.25
            
        if mobile_money[i] == "None":
            churn_prob[i] += 0.15
            
        if complaints_6m[i] >= 2:
            churn_prob[i] += 0.20
            
        if tenure_months[i] < 6:
            churn_prob[i] += 0.15
            
        if weekly_spend[i] < 3000:
            churn_prob[i] += 0.10
            
        churn_prob[i] = min(max(churn_prob[i], 0.01), 0.95)

    churn = np.random.binomial(1, churn_prob)

    df_tz = pd.DataFrame({
        "SubscriberID": subscriber_ids,
        "Provider": providers,
        "Gender": genders,
        "Region": regions,
        "TenureMonths": tenure_months,
        "BundleType": bundle_types,
        "MobileMoney": mobile_money,
        "AverageWeeklySpendTZS": weekly_spend,
        "MonthlySpendTZS": monthly_spend_list,
        "DataUsageGB": data_usage_gb,
        "VoiceMinutes": voice_minutes,
        "LastRechargeDays": last_recharge_days,
        "Complaints6M": complaints_6m,
        "Churn": churn
    })
    
    df_tz.to_csv("data/customer_churn.csv", index=False)
    print("Tanzanian telecom churn dataset saved to data/customer_churn.csv")

if __name__ == "__main__":
    generate_data()
