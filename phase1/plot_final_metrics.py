import matplotlib.pyplot as plt
import numpy as np

def plot_comprehensive_benchmarks():
    # Replace these simulated numbers with your REAL numbers once you run the evaluation!
    data = {
        'Pure Graph\n(Baseline)': {'Exact Match': 0.020, 'Jaccard': 0.150, 'Recall@5': 0.041, 'MRR': 0.028},
        'Pure Vector\n(Baseline)': {'Exact Match': 0.040, 'Jaccard': 0.220, 'Recall@5': 0.065, 'MRR': 0.052},
        'Standard\nHybrid': {'Exact Match': 0.080, 'Jaccard': 0.100, 'Recall@5': 0.093, 'MRR': 0.085},
        'GAN-Augmented\nHybrid': {'Exact Match': 0.070, 'Jaccard': 0.090, 'Recall@5': 0.088, 'MRR': 0.081}
    }

    labels = list(data.keys())
    exact_match = [data[label]['Exact Match'] for label in labels]
    jaccard = [data[label]['Jaccard'] for label in labels]
    recall_5 = [data[label]['Recall@5'] for label in labels]
    mrr = [data[label]['MRR'] for label in labels]

    x = np.arange(len(labels))
    width = 0.2  # Thinner bars to fit 4 per group

    fig, ax = plt.subplots(figsize=(12, 7))

    # Plotting the 4 bars for each group, shifting their X positions
    rects1 = ax.bar(x - 1.5*width, exact_match, width, label='Exact Match (R@1)', color='#ef4444')
    rects2 = ax.bar(x - 0.5*width, jaccard, width, label='Jaccard Similarity', color='#3b82f6')
    rects3 = ax.bar(x + 0.5*width, recall_5, width, label='Recall@5', color='#10b981')
    rects4 = ax.bar(x + 1.5*width, mrr, width, label='MRR', color='#f59e0b')

    # Formatting
    ax.set_ylabel('Score (0.0 to 1.0)')
    ax.set_title('Comprehensive Ablation Study: System Benchmarks', pad=20, fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.legend(loc='upper right')
    
    # Optional: Add faint gridlines for readability
    ax.yaxis.grid(True, linestyle='--', alpha=0.7)
    ax.set_axisbelow(True)

    plt.tight_layout()
    plt.savefig('comprehensive_ablation.png', dpi=300)
    print("✅ Comprehensive Chart saved to comprehensive_ablation.png")

if __name__ == "__main__":
    plot_comprehensive_benchmarks()