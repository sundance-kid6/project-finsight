import pandas as pd
import matplotlib.pyplot as plt
import os

def main():
    print("Loading data...")
    df = pd.read_csv('data/eda/sentiment_agg_merged.csv')
    
    # Pivot sentiment scores
    df_pivot = df.pivot_table(
        index=['cik', 'year'], 
        columns='section', 
        values='E_net_prop'
    ).reset_index()
    df_pivot.rename(columns={'Item 1A': '1a_E_net_prop', 'Item 7': '7_E_net_prop'}, inplace=True)
    
    # Extract targets
    cols_to_keep = ['cik', 'year', 'car1y', 'car1y_ew']
    df_targets = df[cols_to_keep].drop_duplicates(subset=['cik', 'year'])
    
    # Merge
    merged = pd.merge(df_pivot, df_targets, on=['cik', 'year'], how='inner')
    
    # Drop NAs
    merged = merged.dropna(subset=['1a_E_net_prop', 'car1y', 'car1y_ew'])
    
    # Create Quintiles (1 is most negative, 5 is most positive)
    merged['1a_quintile'] = pd.qcut(merged['1a_E_net_prop'], q=5, labels=['Q1 (Most Negative)', 'Q2', 'Q3', 'Q4', 'Q5 (Most Positive)'])
    
    # Group by
    summary = merged.groupby('1a_quintile')[['car1y', 'car1y_ew']].mean().reset_index()
    
    # Plotting
    plt.style.use('ggplot')
    fig, ax = plt.subplots(figsize=(10, 6))
    
    bars = ax.bar(summary['1a_quintile'], summary['car1y_ew'], color='royalblue')
    
    # Format Y axis as percentage
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: '{:.1%}'.format(y)))
    
    plt.title('1-Year Equal-Weighted CAR by Item 1A Sentiment Quintile', fontsize=16)
    plt.xlabel(r'Item 1A Net Sentiment ($E\_net\_prop$)', fontsize=12)
    plt.ylabel('Mean 1-Year Cumulative Abnormal Return', fontsize=12)
    
    # Add value labels
    for bar in bars:
        yval = bar.get_height()
        # Handle negative values for label positioning
        va = 'bottom' if yval >= 0 else 'top'
        offset = 0.001 if yval >= 0 else -0.001
        ax.text(bar.get_x() + bar.get_width()/2, yval + offset, f'{yval:.1%}', ha='center', va=va, fontsize=10, fontweight='bold')
        
    plt.tight_layout()
    os.makedirs('reports/figures', exist_ok=True)
    plt.savefig('reports/figures/car_1y_by_sentiment.png', dpi=300)
    print("Saved plot to reports/figures/car_1y_by_sentiment.png")

if __name__ == '__main__':
    main()
