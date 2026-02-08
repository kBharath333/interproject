import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
df = pd.read_csv("retail_data.csv")

df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
df['TotalAmount'] = df['Quantity'] * df['Price']

df.head()
# Remove missing values
df.dropna(inplace=True)

# Remove duplicates
df.drop_duplicates(inplace=True)
import datetime as dt

today = df['InvoiceDate'].max() + dt.timedelta(days=1)

rfm = df.groupby('CustomerID').agg({
    'InvoiceDate': lambda x: (today - x.max()).days,
    'InvoiceNo': 'count',
    'TotalAmount': 'sum'
})

rfm.columns = ['Recency', 'Frequency', 'Monetary']
rfm.head()
scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm)
wcss = []

for i in range(2, 8):
    kmeans = KMeans(n_clusters=i, random_state=42)
    kmeans.fit(rfm_scaled)
    wcss.append(kmeans.inertia_)

plt.plot(range(2, 8), wcss)
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.title("Elbow Method")
plt.show()
kmeans = KMeans(n_clusters=3, random_state=42)
rfm['Cluster'] = kmeans.fit_predict(rfm_scaled)

rfm.head()
score = silhouette_score(rfm_scaled, rfm['Cluster'])
print("Silhouette Score:", score)
df = df.merge(rfm['Cluster'], on='CustomerID')
df.head()
cluster_summary = rfm.groupby('Cluster').mean()
cluster_summary
popular_products = (
    df.groupby(['Cluster', 'Product'])
      .size()
      .reset_index(name='Count')
      .sort_values(['Cluster', 'Count'], ascending=False)
)

popular_products.head()
def recommend_products(customer_id, n=3):
    cluster = rfm.loc[customer_id, 'Cluster']
    
    bought_products = df[df['CustomerID'] == customer_id]['Product'].unique()
    
    recommendations = popular_products[
        (popular_products['Cluster'] == cluster) &
        (~popular_products['Product'].isin(bought_products))
    ]
    
    return recommendations['Product'].head(n).tolist()
recommend_products("C001")
recommend_products("C001")
