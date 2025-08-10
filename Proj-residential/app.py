import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest

# Load the dataset
df = pd.read_csv("internet_usage_sample.csv")
df['timestamp'] = pd.to_datetime(df['timestamp'])

# 1. Pie Chart: Total MBs by Device
device_usage = df.groupby('device')['data_mb'].sum()
plt.figure(figsize=(6, 6))
plt.pie(device_usage, labels=device_usage.index, autopct='%1.1f%%', startangle=140)
plt.title("Total MBs Used by Device")
plt.axis('equal')
plt.show()

# 2. Bar Chart: Total MBs by Application
app_usage = df.groupby('application')['data_mb'].sum().sort_values(ascending=False)
plt.figure(figsize=(8, 5))
sns.barplot(x=app_usage.index, y=app_usage.values)
plt.ylabel("Total Data (MB)")
plt.xlabel("Application")
plt.title("Total MBs Used by Application")
plt.xticks(rotation=45)
plt.show()

# 3. Heatmap: Application vs Date
df['date'] = df['timestamp'].dt.date
pivot_table = df.pivot_table(values='data_mb', index='application', columns='date', aggfunc='sum', fill_value=0)
plt.figure(figsize=(10, 6))
sns.heatmap(pivot_table, cmap='YlGnBu', annot=True, fmt=".1f")
plt.title("Heatmap of Data Usage by Application and Date")
plt.show()

# 4. Anomaly Detection
data_per_time = df.groupby('timestamp')['data_mb'].sum().reset_index()
model = IsolationForest(contamination=0.05, random_state=42)
data_per_time['anomaly'] = model.fit_predict(data_per_time[['data_mb']])
anomalies = data_per_time[data_per_time['anomaly'] == -1]

plt.figure(figsize=(12, 5))
plt.plot(data_per_time['timestamp'], data_per_time['data_mb'], label='Data Usage')
plt.scatter(anomalies['timestamp'], anomalies['data_mb'], color='red', label='Anomalies')
plt.xlabel("Timestamp")
plt.ylabel("Data Used (MB)")
plt.title("Anomaly Detection in Data Usage")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# 5. Recommendation: Most Efficient Device-Application Pairs (least data usage)
pair_usage = df.groupby(['device', 'application'])['data_mb'].mean().reset_index()
efficient_pairs = pair_usage.sort_values(by='data_mb').head(5)
print("📌 Top 5 Efficient Device-Application Pairs:")
print(efficient_pairs)
