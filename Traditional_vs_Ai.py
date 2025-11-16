import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns

data_set = "Mall_Customers.csv"
pandas_read = pd.read_csv(data_set)
# print(pandas_read.head())


# Take only the required data from the dataset
sub_set_columns = pandas_read[['Age',"Annual Income","Spending Score (1-100)"]]
# print(sub_set_columns.head())

# Here use the standard Scaler to put all the values into the same scale
scaler = StandardScaler()
scaled_data = scaler.fit_transform(sub_set_columns)
# print(scaled_data)

# For applying the conditions in manual way
# Condition 1: Budget Shoppers
cond1 = (sub_set_columns['Annual Income'] < 50) & (sub_set_columns['Spending Score (1-100)'] > 60)

# Condition 2: High-Value Professionals
# Use the bitwise AND operator (&)
cond2 = (sub_set_columns['Annual Income'] > 80) & (sub_set_columns['Age'] >= 30) & (sub_set_columns['Age'] <= 50)

# Condition 3: Miserly Seniors
cond3 = (sub_set_columns['Age'] > 55) & (sub_set_columns['Spending Score (1-100)'] < 40)

# List of segment names corresponding to cond1, cond2, cond3
segment_labels = [
    'Budget Shoppers',
    'High-Value Professionals',
    'Miserly Seniors'
]

# Combine conditions and labels
conditions = [cond1, cond2, cond3]

# Assign segments to a new column
sub_set_columns['Segment_Traditional'] = np.select(
    conditions,
    segment_labels,
    default='General Population' # Label for everyone else
)

# print(sub_set_columns.head())

# # for the K_means try to find the most optimal K point
# wcss = []
# k_range = range(1, 11) # Test K from 1 to 10

# # 2. Loop and train K-Means
# for k in k_range:
#     # We use 'k-means++' initialization for better results
#     kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
#     kmeans.fit(scaled_data) # Use your SCALED data here
#     # 3. Collect the Inertia
#     wcss.append(kmeans.inertia_)

# # 4. Plot the results to find the elbow
# plt.figure(figsize=(10, 6))
# plt.plot(k_range, wcss, marker='o')
# plt.title('Elbow Method for Optimal K')
# plt.xlabel('Number of Clusters (K)')
# plt.ylabel('Inertia (WCSS)')
# plt.grid(True)
# plt.show()


# As we have found the Optimal k point is 5 we can fix that and then train the model
k_means = KMeans(n_clusters=5,init='k-means++',random_state=42,n_init=10)
k_means.fit(scaled_data)


cluster_labels = k_means.predict(scaled_data)
sub_set_columns['Segment_KMeans'] = cluster_labels

# print(sub_set_columns.head(10))

# Assuming 'sub_set_columns' already contains the original features
# AND the 'Segment_KMeans' labels.

cluster_profiles = sub_set_columns.groupby('Segment_KMeans')[
    ['Age', 'Annual Income', 'Spending Score (1-100)']
].mean()

print(cluster_profiles)


# Ensure the Segmentation columns are of type 'category' for better plotting
sub_set_columns['Segment_KMeans'] = sub_set_columns['Segment_KMeans'].astype('category')
sub_set_columns['Segment_Traditional'] = sub_set_columns['Segment_Traditional'].astype('category')

# Set a style for better visualization
sns.set_style("whitegrid")

# --- Plot 1: Traditional Segments (Hard Cut-offs) ---
plt.figure(figsize=(12, 6))
sns.scatterplot(
    x='Annual Income', 
    y='Spending Score (1-100)', 
    hue='Segment_Traditional', # Color points by the Traditional Segment
    data=sub_set_columns, 
    palette='Set1',
    s=80
)
plt.title('Plot 1: Traditional (Rule-Based) Customer Segmentation', fontsize=16)
plt.xlabel('Annual Income ', fontsize=12)
plt.ylabel('Spending Score (1-100)', fontsize=12)
plt.legend(title='Traditional Segment', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.show()

# --- Plot 2: K-Means Segments (Data-Driven Groups) ---
plt.figure(figsize=(12, 6))
sns.scatterplot(
    x='Annual Income', 
    y='Spending Score (1-100)', 
    hue='Segment_KMeans', # Color points by the K-Means Cluster ID
    data=sub_set_columns, 
    palette='viridis', # A distinct color palette is usually better for K-Means
    s=80
)

# Optional: Plot the K-Means centroids for reference
# Since you used scaled data for K-Means, you would need to inverse_transform 
# the centroids to plot them on the unscaled axes, but we will skip that for simplicity here.

plt.title('Plot 2: AI/ML (K-Means) Customer Segmentation', fontsize=16)
plt.xlabel('Annual Income', fontsize=12)
plt.ylabel('Spending Score (1-100)', fontsize=12)
plt.legend(title='K-Means Cluster ID', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.show()