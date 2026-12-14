import pandas as pd
import matplotlib.pyplot as plt
import os
from linearmodels import PanelOLS
from scipy.stats import mstats

def winsorize_series(s, limits=[0.01, 0.01]):
    return mstats.winsorize(s, limits=limits)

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
    
    # Extract targets and controls
    cols_to_keep = ['cik', 'year', 'car1y', 'car1y_ew', 'log_at', 'leverage', 'btm', 'roa', 'loss']
    df_controls = df[cols_to_keep].drop_duplicates(subset=['cik', 'year'])
    
    # Merge
    panel_df = pd.merge(df_pivot, df_controls, on=['cik', 'year'], how='inner')
    
    # Drop NAs
    all_req_cols = ['1a_E_net_prop', 'car1y', 'car1y_ew', 'log_at', 'leverage', 'btm', 'roa', 'loss']
    panel_df = panel_df.dropna(subset=all_req_cols).copy()
    
    # Winsorize continuous controls
    controls = ['log_at', 'leverage', 'btm', 'roa']
    for col in controls:
        panel_df[col] = winsorize_series(panel_df[col].values)
        
    # Set multi-index for linearmodels
    panel_df['const'] = 1.0
    panel_df = panel_df.set_index(['cik', 'year'])
    
    print("Running First-Stage Regression to extract Residual Sentiment...")
    exog_vars = ['const', 'log_at', 'leverage', 'btm', 'roa', 'loss']
    
    # Regress Sentiment on Controls + Entity/Time FE
    mod = PanelOLS(dependent=panel_df['1a_E_net_prop'], exog=panel_df[exog_vars], entity_effects=True, time_effects=True)
    res = mod.fit(cov_type='robust')
    
    print("Extracting Residuals...")
    # Get residuals
    panel_df['residual_sentiment'] = res.resids
    
    # Sort residuals into Quintiles
    panel_df['resid_quintile'] = pd.qcut(panel_df['residual_sentiment'], q=5, labels=['Q1 (Most Negative)', 'Q2', 'Q3', 'Q4', 'Q5 (Most Positive)'])
    
    print("\nCalculating Mean CAR by Residual Quintile:")
    summary = panel_df.groupby('resid_quintile')[['car1y', 'car1y_ew']].mean().reset_index()
    print(summary)
    
    # Plotting
    plt.style.use('ggplot')
    fig, ax = plt.subplots(figsize=(10, 6))
    
    bars = ax.bar(summary['resid_quintile'], summary['car1y_ew'], color='darkorchid')
    
    # Format Y axis as percentage
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: '{:.1%}'.format(y)))
    
    plt.title('Figure 2 - 1-Year CAR by Residualized Item 1A Sentiment Quintile\n(Controlling for Firm/Year FE, Size, Leverage, BTM, ROA)', fontsize=14)
    plt.xlabel('Residual Item 1A Sentiment (\u03B5)', fontsize=12)
    plt.ylabel('Mean 1-Year Cumulative Abnormal Return', fontsize=12)
    
    # Add value labels
    for bar in bars:
        yval = bar.get_height()
        va = 'bottom' if yval >= 0 else 'top'
        offset = 0.005 if yval >= 0 else -0.005
        ax.text(bar.get_x() + bar.get_width()/2, yval + offset, f'{yval:.1%}', ha='center', va=va, fontsize=10, fontweight='bold')
        
    plt.tight_layout()
    os.makedirs('reports/figures', exist_ok=True)
    out_path = 'reports/figures/residualized_car_1y.png'
    plt.savefig(out_path, dpi=300)
    print(f"\nSaved plot to {out_path}")

if __name__ == '__main__':
    main()
