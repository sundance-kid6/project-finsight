import pandas as pd
import matplotlib.pyplot as plt
import os
import warnings

warnings.filterwarnings("ignore")

def main():
    print("Loading data...")
    df = pd.read_csv('data/scored/sentiment_agg.csv')
    
    # Extract Net Proportion (E_net_prop)
    df_1a = df[df['section'] == 'Item 1A']['E_net_prop'].dropna()
    df_7 = df[df['section'] == 'Item 7']['E_net_prop'].dropna()
    
    # Plotting
    plt.style.use('ggplot')
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    
    # Item 1A Plot
    ax1.hist(df_1a, bins=60, color='#E05C5C', alpha=0.85, edgecolor='white', linewidth=0.5)
    ax1.axvline(df_1a.mean(), color='black', lw=1.5, ls='--', label=f'Mean: {df_1a.mean():.3f}')
    ax1.set_title('Item 1A: Risk Factors (Structurally Negative)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Count')
    ax1.legend(loc='upper right')
    
    # Item 7 Plot
    ax2.hist(df_7, bins=60, color='#5C9BE0', alpha=0.85, edgecolor='white', linewidth=0.5)
    ax2.axvline(df_7.mean(), color='black', lw=1.5, ls='--', label=f'Mean: {df_7.mean():.3f}')
    ax2.set_title('Item 7: MD&A (Higher Variance & Neutrality)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Count')
    ax2.set_xlabel(r'Net Sentiment Proportion ($E\_net\_prop$)', fontsize=12)
    ax2.legend(loc='upper right')
    
    # Global formatting
    plt.suptitle('Figure 1 - Sentiment Distribution Comparison (Item 1A vs. Item 7)', fontsize=14, y=0.96, fontweight='bold')
    plt.xlim(-1.0, 1.0)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    os.makedirs('reports/figures', exist_ok=True)
    out_path = 'reports/figures/f434_fig01_combined_dist.png'
    plt.savefig(out_path, dpi=300)
    print(f"Saved plot to {out_path}")

if __name__ == '__main__':
    main()
