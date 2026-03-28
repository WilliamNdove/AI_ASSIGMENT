"""
K-Means Clustering of Dense Network Topology with Energy Analysis
CMPG 313 - Artificial Intelligence Assignment - FIXED VERSION
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

def generate_network_topology(n_nodes=650, grid_size=100):
    nodes = []
    
    n1 = int(n_nodes * 0.35)
    x1 = np.random.normal(20, 8, n1)
    y1 = np.random.normal(20, 8, n1)
    
    n2 = int(n_nodes * 0.35)
    x2 = np.random.normal(80, 10, n2)
    y2 = np.random.normal(80, 10, n2)
    
    n3 = int(n_nodes * 0.20)
    x3 = np.random.normal(50, 12, n3)
    y3 = np.random.normal(50, 12, n3)
    
    n4 = n_nodes - (n1 + n2 + n3)
    x4 = np.random.uniform(0, grid_size, n4)
    y4 = np.random.uniform(0, grid_size, n4)
    
    x = np.concatenate([x1, x2, x3, x4])
    y = np.concatenate([y1, y2, y3, y4])
    
    center_x, center_y = grid_size/2, grid_size/2
    distances = np.sqrt((x - center_x)**2 + (y - center_y)**2)
    base_energy = 100 * (1 - distances / (grid_size * 0.8))
    noise = np.random.normal(0, 8, n_nodes)
    energy = np.clip(base_energy + noise, 15, 100)
    
    critical_indices = np.random.choice(n_nodes, size=int(n_nodes*0.05), replace=False)
    energy[critical_indices] = np.random.uniform(10, 25, len(critical_indices))
    
    df = pd.DataFrame({
        'node_id': range(n_nodes),
        'x': x,
        'y': y,
        'energy': energy
    })
    return df

def apply_kmeans_clustering(df, k=7):
    X = df[['x', 'y']].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    df['cluster'] = kmeans.fit_predict(X_scaled)
    df['cluster'] = df['cluster'].astype('category')
    
    centers_scaled = kmeans.cluster_centers_
    centers_original = scaler.inverse_transform(centers_scaled)
    df_centers = pd.DataFrame(centers_original, columns=['x', 'y'])
    df_centers['cluster'] = range(k)
    
    return df, kmeans, df_centers

def analyze_energy_distribution(df):
    energy_stats = df.groupby('cluster')['energy'].agg([
        'count', 'mean', 'std', 'min', 'max'
    ]).round(2)
    
    critical_nodes = df.loc[df.groupby('cluster')['energy'].idxmin()][
        ['node_id', 'cluster', 'x', 'y', 'energy']
    ].sort_values('energy')
    
    return energy_stats, critical_nodes

def plot_2d_network(df, df_centers, k):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    ax1 = axes[0]
    scatter1 = ax1.scatter(df['x'], df['y'], c=df['cluster'].cat.codes, 
                           cmap='tab10', s=30, alpha=0.7)
    ax1.scatter(df_centers['x'], df_centers['y'], c='red', marker='X', 
                s=200, label='Cluster Centers')
    ax1.set_xlabel('X Coordinate')
    ax1.set_ylabel('Y Coordinate')
    ax1.set_title(f'K-Means Clustering Results (k={k})')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    plt.colorbar(scatter1, ax=ax1, label='Cluster ID')
    
    ax2 = axes[1]
    scatter2 = ax2.scatter(df['x'], df['y'], c=df['energy'], 
                           cmap='RdYlGn', s=30, alpha=0.7, vmin=0, vmax=100)
    ax2.set_xlabel('X Coordinate')
    ax2.set_ylabel('Y Coordinate')
    ax2.set_title(f'Energy Distribution Across Network')
    ax2.grid(True, alpha=0.3)
    plt.colorbar(scatter2, ax=ax2, label='Energy Level')
    
    plt.tight_layout()
    plt.savefig(f'2d_visualization_k{k}.png', dpi=150, bbox_inches='tight')
    plt.close()

def plot_3d_energy_surface(df, k):
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    scatter = ax.scatter(df['x'], df['y'], df['energy'], 
                         c=df['energy'], cmap='RdYlGn', s=30, alpha=0.7,
                         vmin=0, vmax=100)
    
    ax.set_xlabel('X Coordinate')
    ax.set_ylabel('Y Coordinate')
    ax.set_zlabel('Energy Level')
    ax.set_title(f'3D Energy Surface Plot (k={k})')
    
    plt.colorbar(scatter, ax=ax, shrink=0.5, aspect=10, label='Energy Level')
    plt.tight_layout()
    plt.savefig(f'3d_energy_plot_k{k}.png', dpi=150, bbox_inches='tight')
    plt.close()

def plot_energy_by_cluster(df, energy_stats, k):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    ax1 = axes[0]
    ax1.bar(range(len(energy_stats)), energy_stats['mean'], 
            color='steelblue', alpha=0.7)
    ax1.errorbar(range(len(energy_stats)), energy_stats['mean'], 
                 yerr=energy_stats['std'], fmt='o', color='red', capsize=5)
    ax1.set_xlabel('Cluster')
    ax1.set_ylabel('Average Energy')
    ax1.set_title(f'Average Energy per Cluster (k={k})')
    ax1.set_xticks(range(len(energy_stats)))
    ax1.set_xticklabels(energy_stats.index)
    ax1.grid(True, alpha=0.3, axis='y')
    
    ax2 = axes[1]
    df.boxplot(column='energy', by='cluster', ax=ax2)
    ax2.set_xlabel('Cluster')
    ax2.set_ylabel('Energy Level')
    ax2.set_title(f'Energy Distribution by Cluster (k={k})')
    
    plt.suptitle('')
    plt.tight_layout()
    plt.savefig(f'energy_by_cluster_k{k}.png', dpi=150, bbox_inches='tight')
    plt.close()

def main():
    print("="*60)
    print("K-MEANS CLUSTERING OF DENSE NETWORK TOPOLOGY")
    print("CMPG 313 - Artificial Intelligence Assignment")
    print("="*60)
    
    print("\n[1] Generating network topology with 650 nodes...")
    df_original = generate_network_topology(n_nodes=650)
    print(f"    Generated {len(df_original)} nodes")
    print(f"    Energy range: {df_original['energy'].min():.2f} - {df_original['energy'].max():.2f}")
    
    print("\n[2] Applying K-Means clustering (k=7)...")
    df_k7, kmeans_k7, centers_k7 = apply_kmeans_clustering(df_original.copy(), k=7)
    energy_stats_k7, critical_nodes_k7 = analyze_energy_distribution(df_k7)
    print(f"    Cluster sizes: {dict(df_k7['cluster'].value_counts().sort_index())}")
    
    print("\n[3] Generating visualizations for k=7...")
    plot_2d_network(df_k7, centers_k7, k=7)
    plot_3d_energy_surface(df_k7, k=7)
    plot_energy_by_cluster(df_k7, energy_stats_k7, k=7)
    
    print("\n" + "-"*40)
    print("ENERGY STATISTICS BY CLUSTER (k=7):")
    print("-"*40)
    print(energy_stats_k7.to_string())
    
    print("\nCRITICAL NODES (Lowest Energy in Each Cluster):")
    print(critical_nodes_k7.to_string(index=False))
    
    print("\n[4] Running K-Means with k=3...")
    df_k3, kmeans_k3, centers_k3 = apply_kmeans_clustering(df_original.copy(), k=3)
    energy_stats_k3, critical_nodes_k3 = analyze_energy_distribution(df_k3)
    print(f"    Cluster sizes: {dict(df_k3['cluster'].value_counts().sort_index())}")
    
    print("\n[5] Generating visualizations for k=3...")
    plot_2d_network(df_k3, centers_k3, k=3)
    plot_3d_energy_surface(df_k3, k=3)
    plot_energy_by_cluster(df_k3, energy_stats_k3, k=3)
    
    print("\n" + "-"*40)
    print("ENERGY STATISTICS BY CLUSTER (k=3):")
    print("-"*40)
    print(energy_stats_k3.to_string())
    
    print("\n" + "="*60)
    print("ASSIGNMENT COMPLETED!")
    print("="*60)

if __name__ == "__main__":
    main()