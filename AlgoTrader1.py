import streamlit as st
import yfinance as yf
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint
import plotly.graph_objects as go

# --- 1. PAGE CONFIGURATION ---
st.set_page_config(page_title="Quant Pairs Trader", layout="wide")
st.title("⚡ Statistical Arbitrage: Pairs Trading Dashboard")
st.markdown("""
This tool analyzes two assets to find **Cointegration** (statistical correlation). 
If cointegrated, it calculates the **Spread** and **Z-Score** to identify trading signals based on Mean Reversion.
""")

# --- 2. SIDEBAR: USER INPUTS ---
st.sidebar.header("Strategy Parameters")
st.sidebar.write("Select two assets that historically move together.")

# Default to Gold (GLD) and Silver (SLV) as a classic example
ticker_1 = st.sidebar.text_input("Asset A (The 'Dog')", value='GLD')
ticker_2 = st.sidebar.text_input("Asset B (The 'Owner')", value='SLV')
start_date = st.sidebar.date_input("Start Analysis Date", pd.to_datetime('2023-01-01'))

# --- 3. HELPER FUNCTIONS ---

@st.cache_data
def load_data(t1, t2, start):
    """
    Fetches adjusted close prices from Yahoo Finance.
    Uses st.cache_data so we don't spam the API on every refresh.
    """
    try:
        # Fetch the dataframe without immediately selecting columns
        df = yf.download([t1, t2], start=start, progress=False)
        
        # Check if the dataframe is empty
        if df.empty:
            st.error("No data returned from Yahoo Finance. Check your internet connection or ticker symbols.")
            return pd.DataFrame()
            
        # Handle the column selection robustly
        # Recent yfinance versions might return different structures or missing 'Adj Close'
        if 'Adj Close' in df:
            data = df['Adj Close']
        elif 'Close' in df:
            data = df['Close']
        else:
            st.error("Returned data does not contain 'Adj Close' or 'Close' prices.")
            return pd.DataFrame()
            
        # Drop rows where data is missing to ensure alignment
        return data.dropna()
    except Exception as e:
        st.error(f"Error fetching data: {e}")
        return pd.DataFrame()

def calculate_metrics(df, t1, t2):
    """
    Performs the core quantitative analysis:
    1. Cointegration Test (Engle-Granger)
    2. Hedge Ratio calculation (OLS Regression)
    3. Spread & Z-Score generation
    """
    # 1. Cointegration Test
    # The null hypothesis is that there is NO cointegration. 
    # Low p-value (<0.05) means we reject null -> They ARE cointegrated.
    score, p_value, _ = coint(df[t1], df[t2])
    
    # 2. Calculate Hedge Ratio using OLS (Linear Regression)
    # Formula: Asset_A = Beta * Asset_B + Error
    # The 'Beta' is our Hedge Ratio.
    x = sm.add_constant(df[t2])
    y = df[t1]
    model = sm.OLS(y, x).fit()
    hedge_ratio = model.params[t2]
    
    # 3. Calculate the Spread
    # Spread = Asset_A - (Hedge_Ratio * Asset_B)
    spread = df[t1] - (hedge_ratio * df[t2])
    
    # 4. Normalize Spread to Z-Score
    # Z = (Spread - Mean) / Std_Dev
    z_score = (spread - spread.mean()) / spread.std()
    
    return p_value, hedge_ratio, spread, z_score

def backtest_strategy(z_score, spread):
    """
    Simulates a simple trading strategy:
    - Short the spread when Z-Score > 2 (Overvalued)
    - Long the spread when Z-Score < -2 (Undervalued)
    """
    signals = pd.DataFrame(index=z_score.index)
    signals['z'] = z_score
    signals['spread'] = spread
    signals['position'] = 0
    
    # Generate Signals
    # -1 means Short, +1 means Long, 0 means Neutral
    signals.loc[signals['z'] > 2, 'position'] = -1
    signals.loc[signals['z'] < -2, 'position'] = 1
    
    # In a real strategy, you would hold until Z returns to 0.
    # For this simple vectorized backtest, we assume we are in the market 
    # only on days where the signal is active.
    
    # Calculate returns of the spread
    spread_daily_returns = signals['spread'].diff()
    
    # Strategy Returns = Position(yesterday) * Return(today)
    signals['strategy_returns'] = signals['position'].shift(1) * spread_daily_returns
    
    # Cumulative Profit
    cumulative_profit = signals['strategy_returns'].cumsum()
    
    return cumulative_profit

# --- 4. MAIN APPLICATION LOGIC ---

if st.sidebar.button("Run Analysis"):
    # 1. Fetch Data
    with st.spinner('Fetching market data...'):
        df = load_data(ticker_1, ticker_2, start_date)
    
    # Check if data was fetched correctly
    if not df.empty and ticker_1 in df.columns and ticker_2 in df.columns:
        
        # 2. Run Quant Math
        try:
            p_val, ratio, spread, z_score = calculate_metrics(df, ticker_1, ticker_2)
            
            # 3. Display Key Metrics
            col1, col2, col3 = st.columns(3)
            
            # Color code the p-value metric
            is_coint = p_val < 0.05
            p_val_color = "normal" if is_coint else "off"
            
            col1.metric("Cointegration p-value", f"{p_val:.4f}", 
                        delta="Statistically Significant" if is_coint else "Not Significant",
                        delta_color=p_val_color)
            
            col2.metric("Hedge Ratio", f"{ratio:.3f}")
            col3.metric("Current Z-Score", f"{z_score.iloc[-1]:.2f}")
            
            # 4. Plot 1: Z-Score (The Trading Signal)
            st.subheader("1. Trading Signals (Z-Score)")
            st.caption("Buy/Sell signals occur when the line crosses the red or green dashed thresholds.")
            
            fig_z = go.Figure()
            fig_z.add_trace(go.Scatter(x=z_score.index, y=z_score, name='Z-Score', line=dict(color='blue', width=1.5)))
            
            # Threshold Lines
            fig_z.add_hline(y=2, line_dash="dash", line_color="red", annotation_text="Short Signal (+2 Std Dev)")
            fig_z.add_hline(y=-2, line_dash="dash", line_color="green", annotation_text="Long Signal (-2 Std Dev)")
            fig_z.add_hline(y=0, line_color="black", line_width=1)
            
            fig_z.update_layout(template="plotly_white")
            st.plotly_chart(fig_z, use_container_width=True)
            
            # 5. Plot 2: Backtest Performance
            st.subheader("2. Strategy Performance (Backtest)")
            st.caption(f"Hypothetical P&L if you traded the {ticker_1}/{ticker_2} spread based on these signals.")
            
            pnl = backtest_strategy(z_score, spread)
            
            fig_pnl = go.Figure()
            fig_pnl.add_trace(go.Scatter(x=pnl.index, y=pnl, fill='tozeroy', name='Cumulative P&L', line=dict(color='green')))
            fig_pnl.update_layout(template="plotly_white", yaxis_title="Profit/Loss ($)")
            
            st.plotly_chart(fig_pnl, use_container_width=True)
            
            # 6. Final Verdict
            st.markdown("### Analysis Verdict")
            if is_coint:
                st.success(f"✅ **PASS:** {ticker_1} and {ticker_2} are cointegrated (p-value < 0.05). The Mean Reversion strategy is statistically valid for this pair.")
            else:
                st.error(f"❌ **FAIL:** {ticker_1} and {ticker_2} are NOT cointegrated (p-value > 0.05). The spread does not reliably revert to the mean. Trading this pair is risky.")
        except Exception as e:
            st.error(f"An error occurred during calculation: {e}")
            
    else:
        st.warning(f"Could not find data for {ticker_1} or {ticker_2}. Please check the ticker symbols.")
else:
    st.info("👈 Enter two ticker symbols in the sidebar and click 'Run Analysis' to start.")
