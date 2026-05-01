import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
from sklearn.ensemble import IsolationForest

# ================== SETUP ==================
# Create output folder
base_path = os.path.dirname(os.path.dirname(__file__))
output_path = os.path.join(base_path, "output")
os.makedirs(output_path, exist_ok=True)

# Load dataset
file_path = os.path.join(base_path, "data", "network_logs.csv")
data = pd.read_csv(file_path)

# ================== DATA PREVIEW ==================
print("DATA PREVIEW:")
print(data.head())

# ================== BASIC ANALYSIS ==================
print("\nTop Source IPs:")
print(data['source_ip'].value_counts())

print("\nPort Usage:")
print(data['port'].value_counts())

# ================== SUSPICIOUS ACTIVITY ==================
failed = data[data['login_status'] == 'failed']
suspicious_ips = failed['source_ip'].value_counts()

print("\nSuspicious IPs (failed logins > 3):")
print(suspicious_ips[suspicious_ips > 3])

# Unusual Ports
common_ports = [80, 443, 22]
unusual_ports = data[~data['port'].isin(common_ports)]

print("\nUnusual Port Access:")
print(unusual_ports[['source_ip', 'port']])

# ================== ML ANOMALY DETECTION ==================
features = data[['port', 'bytes']]
model = IsolationForest(contamination=0.2, random_state=42)

data['anomaly'] = model.fit_predict(features)

print("\nAnomalies Detected:")
print(data[data['anomaly'] == -1])

# ================== VISUALIZATIONS ==================

# 1. Bar Chart - Top IPs
plt.figure(figsize=(8,5))
data['source_ip'].value_counts().plot(kind='bar')
plt.title("Top Source IP Activity")
plt.xlabel("IP Address")
plt.ylabel("Count")
plt.savefig(os.path.join(output_path, "bar_chart_ips.png"))
plt.show()

# 2. Pie Chart - Protocol Distribution
plt.figure(figsize=(6,6))
data['protocol'].value_counts().plot(
    kind='pie', autopct='%1.1f%%', startangle=90
)
plt.title("Protocol Distribution")
plt.ylabel("")
plt.savefig(os.path.join(output_path, "pie_protocol.png"))
plt.show()

# 3. Histogram - Bytes Distribution
plt.figure(figsize=(8,5))
plt.hist(data['bytes'], bins=10)
plt.title("Bytes Distribution")
plt.xlabel("Bytes")
plt.ylabel("Frequency")
plt.savefig(os.path.join(output_path, "hist_bytes.png"))
plt.show()

# 4. Box Plot - Outliers
plt.figure(figsize=(6,4))
sns.boxplot(x=data['bytes'])
plt.title("Box Plot of Bytes")
plt.savefig(os.path.join(output_path, "boxplot_bytes.png"))
plt.show()

# 5. Heatmap
plt.figure(figsize=(6,4))
sns.heatmap(data[['port','bytes']].corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.savefig(os.path.join(output_path, "heatmap.png"))
plt.show()

# 6. Scatter Plot
plt.figure(figsize=(6,4))
plt.scatter(data['port'], data['bytes'])
plt.title("Port vs Bytes")
plt.xlabel("Port")
plt.ylabel("Bytes")
plt.savefig(os.path.join(output_path, "scatter_plot.png"))
plt.show()

# 7. Count Plot - Login Status
plt.figure(figsize=(6,4))
sns.countplot(x='login_status', data=data)
plt.title("Login Status Count")
plt.savefig(os.path.join(output_path, "login_status.png"))
plt.show()

# ================== NETWORK GRAPH ==================
G = nx.from_pandas_edgelist(data, 'source_ip', 'destination_ip')

plt.figure(figsize=(8,6))
nx.draw(G, with_labels=True, node_size=2000)
plt.title("Network Traffic Graph")
plt.savefig(os.path.join(output_path, "network_graph.png"))
plt.show()