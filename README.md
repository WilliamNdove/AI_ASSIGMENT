README.md 
# K-Means Clustering Assignment - CMPG 313

## Student Information
- **Name:** [YOUR NAME]
- **Student Number:** [YOUR NUMBER]
- **Course:** CMPG 313 - Artificial Intelligence
- **Date:** March 28, 2026

## Assignment Objective
Apply K-Means clustering to a dense network topology with 650+ nodes, analyze energy distribution, and compare results with different k values.

## Results Summary

### Configuration
- **Total Nodes:** 650
- **Energy Range:** 10.64 - 100.00

### K=7 Clustering Results
| Cluster | Count | Mean Energy | Min Energy | Max Energy |
|---------|-------|-------------|------------|------------|
| 0 | 242 | 45.81 | 10.64 | 74.21 |
| 1 | 76 | 57.27 | 14.11 | 100.00 |
| 2 | 38 | 64.39 | 12.93 | 89.95 |
| 3 | 18 | 50.81 | 22.38 | 84.66 |
| 4 | 99 | 38.50 | 15.00 | 67.65 |
| 5 | 93 | 82.24 | 11.54 | 100.00 |
| 6 | 84 | 40.96 | 14.45 | 70.69 |

### K=3 Clustering Results (Modified)
| Cluster | Count | Mean Energy | Min Energy | Max Energy |
|---------|-------|-------------|------------|------------|
| 0 | 248 | 43.97 | 14.45 | 75.05 |
| 1 | 152 | 74.56 | 11.54 | 100.00 |
| 2 | 250 | 45.85 | 10.64 | 74.21 |

### Critical Nodes
The lowest energy node across the network is **Node 192** with energy **10.64**.

## Key Observations
1. **Cluster Merging:** Changing k from 7 to 3 merges smaller clusters (sizes 18-38) into larger regional groups
2. **Energy Distribution:** High-energy nodes (up to 100) and low-energy nodes (down to 10.64) exist in both configurations
3. **Critical Nodes:** Low-energy nodes are distributed across clusters, requiring attention in all regions
4. **Visualization:** 3D surface plots effectively show energy topography across the network

## Algorithm Limitations
- K-means requires pre-specifying k (number of clusters)
- Clusters assume spherical shapes
- Energy levels analyzed post-clustering (not used in clustering)
- Results vary with random initialization

## Files in Repository
| File | Description |
|------|-------------|
| `kmeans.py` | Main Python script (runs both k=7 and k=3) |
| `complete_output.txt` | Complete console output |
| `2d_visualization_k7.png` | 2D cluster visualization (k=7) |
| `2d_visualization_k3.png` | 2D cluster visualization (k=3) |
| `3d_energy_plot_k7.png` | 3D energy surface (k=7) |
| `3d_energy_plot_k3.png` | 3D energy surface (k=3) |
| `energy_by_cluster_k7.png` | Energy distribution (k=7) |
| `energy_by_cluster_k3.png` | Energy distribution (k=3) |

## How to Run
```bash
# Install dependencies
pip install numpy pandas matplotlib scikit-learn

# Run the script
python kmeans.py
