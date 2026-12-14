import pandas as pd
import numpy as np
from scipy.stats import mstats

try:
    from linearmodels import PanelOLS, FamaMacBeth
except ImportError:
    raise ImportError("Please ensure linearmodels is installed. Try: pip install linearmodels")

def winsorize_series(s, limits=[0.01, 0.01]):
    return mstats.winsorize(s, limits=limits)

def main():
    print("Loading data...")
    df = pd.read_csv('data/eda/sentiment_agg_merged.csv')
    
    # 1. Pivot sentiment scores
    df_pivot = df.pivot_table(
        index=['cik', 'year'], 
        columns='section', 
        values='E_net_prop'
    ).reset_index()
    df_pivot.rename(columns={'Item 1A': '1a_E_net_prop', 'Item 7': '7_E_net_prop'}, inplace=True)
    
    # 2. Extract targets and controls
    cols_to_keep = ['cik', 'year', 'car3d', 'car30d', 'car1y', 'car3d_ew', 'car30d_ew', 'car1y_ew', 
                    'log_at', 'leverage', 'btm', 'roa', 'sales_growth', 'loss', 'rd_at']
    # Keep one row per cik-year for the target and control vars
    df_controls = df[cols_to_keep].drop_duplicates(subset=['cik', 'year'])
    
    # Merge pivoted sentiment with controls
    panel_df = pd.merge(df_pivot, df_controls, on=['cik', 'year'], how='inner')
    
    print(f"Panel shape before dropna: {panel_df.shape}")
    
    # 3. Winsorize controls at 1% and 99%
    controls = ['log_at', 'leverage', 'btm', 'roa', 'sales_growth', 'rd_at']
    print("Winsorizing controls...")
    for col in controls:
        # Fill NA with median or just leave NA before winsorizing. 
        # mstats.winsorize does not handle NaNs well, it masks them. 
        # Let's drop NAs for the required columns first so winsorize is clean.
        pass

    # Drop rows missing targets or sentiment or controls before winsorizing
    all_req_cols = ['1a_E_net_prop', '7_E_net_prop'] + cols_to_keep[2:] 
    panel_df = panel_df.dropna(subset=all_req_cols).copy()
    print(f"Panel shape after dropna: {panel_df.shape}")

    for col in controls:
        panel_df[col] = winsorize_series(panel_df[col].values)

    # 4. Set multi-index for linearmodels
    panel_df['const'] = 1.0
    panel_df = panel_df.set_index(['cik', 'year'])
    
    controls_and_const = ['const'] + controls + ['loss']
    
    targets = ['car3d', 'car30d', 'car1y', 'car3d_ew', 'car30d_ew', 'car1y_ew']
    sections = [('Item 1A', '1a_E_net_prop'), ('Item 7', '7_E_net_prop')]
    
    with open('reports/regression_results.txt', 'w') as f:
        for section_name, sentiment_col in sections:
            f.write(f"\n{'='*80}\n")
            f.write(f"REGRESSIONS FOR {section_name.upper()}\n")
            f.write(f"{'='*80}\n")
            print(f"\nRunning regressions for {section_name}...")
            
            exog_vars = [sentiment_col] + controls_and_const
            
            for target in targets:
                header = f"\n{'-'*40}\nTarget: {target} | Independent Var: {sentiment_col}\n{'-'*40}\n"
                f.write(header)
                print(f"  -> Target: {target}")
                
                # Fama-MacBeth
                try:
                    fmb = FamaMacBeth(dependent=panel_df[target], exog=panel_df[exog_vars])
                    res_fmb = fmb.fit(cov_type='kernel', kernel='newey-west')
                    f.write("\n--- Fama-MacBeth ---\n")
                    f.write(res_fmb.summary.as_text())
                except Exception as e:
                    err_msg = f"FMB Error for {target}: {e}\n"
                    f.write(err_msg)
                    print(err_msg.strip())
                    
                # Panel OLS with Entity and Time Fixed Effects
                try:
                    pols = PanelOLS(dependent=panel_df[target], exog=panel_df[exog_vars], 
                                    entity_effects=True, time_effects=True)
                    res_pols = pols.fit(cov_type='robust')
                    f.write("\n--- PanelOLS (Entity/Time FE) ---\n")
                    f.write(res_pols.summary.as_text())
                except Exception as e:
                    err_msg = f"PanelOLS Error for {target}: {e}\n"
                    f.write(err_msg)
                    print(err_msg.strip())

    print("\nResults saved to reports/regression_results.txt")

if __name__ == "__main__":
    main()
