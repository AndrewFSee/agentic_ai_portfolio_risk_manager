"""
Decision Trace Viewer - Streamlit Application.

Interactive viewer for exploring backtest decision traces.
Allows filtering by date, ticker, constraint, and stress status.

Usage:
    streamlit run apps/trace_viewer.py -- --trace-path artifacts/run_id/decision_trace.parquet

Or from the run directory:
    streamlit run apps/trace_viewer.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

try:
    import streamlit as st
except ImportError:
    print("Streamlit not installed. Install with: pip install streamlit")
    print("Or: uv pip install streamlit")
    sys.exit(1)


def load_trace_data(trace_path: Path) -> pd.DataFrame:
    """Load decision trace from parquet or CSV."""
    if trace_path.suffix == ".parquet":
        return pd.read_parquet(trace_path)
    else:
        return pd.read_csv(trace_path, parse_dates=["date"])


def load_summary(run_dir: Path) -> dict | None:
    """Load decision trace summary if available."""
    summary_path = run_dir / "decision_trace_summary.json"
    if summary_path.exists():
        with open(summary_path) as f:
            return json.load(f)
    return None


def get_tickers_from_df(df: pd.DataFrame) -> list[str]:
    """Extract ticker list from DataFrame columns."""
    tickers = set()
    for col in df.columns:
        if col.startswith("new_weight_"):
            tickers.add(col.replace("new_weight_", ""))
    return sorted(tickers)


def get_binding_constraints(df: pd.DataFrame) -> list[str]:
    """Extract unique binding constraints."""
    constraints = set()
    if "binding_constraints" in df.columns:
        for val in df["binding_constraints"].dropna():
            if val:
                for c in str(val).split(","):
                    if c.strip():
                        constraints.add(c.strip())
    return sorted(constraints)


def filter_dataframe(
    df: pd.DataFrame,
    date_range: tuple,
    selected_ticker: str | None,
    selected_constraint: str | None,
    stress_filter: str,
) -> pd.DataFrame:
    """Apply filters to DataFrame."""
    filtered = df.copy()
    
    # Date range filter
    if date_range and len(date_range) == 2:
        start, end = date_range
        filtered = filtered[
            (filtered["date"] >= pd.Timestamp(start)) &
            (filtered["date"] <= pd.Timestamp(end))
        ]
    
    # Constraint filter
    if selected_constraint and selected_constraint != "All":
        filtered = filtered[
            filtered["binding_constraints"].fillna("").str.contains(selected_constraint)
        ]
    
    # Stress filter
    if stress_filter != "All" and "stress_passed" in filtered.columns:
        if stress_filter == "Passed":
            filtered = filtered[filtered["stress_passed"] == True]
        elif stress_filter == "Failed":
            filtered = filtered[filtered["stress_passed"] == False]
    
    return filtered


def display_rebalance_detail(row: pd.Series, tickers: list[str]) -> None:
    """Display detailed view for a single rebalance."""
    st.markdown(f"### Rebalance: {row['date'].strftime('%Y-%m-%d')}")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Portfolio Weights")
        weights_data = []
        for ticker in tickers:
            prev_w = row.get(f"prev_weight_{ticker}", 0)
            new_w = row.get(f"new_weight_{ticker}", 0)
            change = new_w - prev_w
            weights_data.append({
                "Ticker": ticker,
                "Previous": f"{prev_w:.2%}",
                "New": f"{new_w:.2%}",
                "Change": f"{change:+.2%}",
            })
        st.dataframe(pd.DataFrame(weights_data), hide_index=True)
    
    with col2:
        st.markdown("#### Aggregated Forecasts")
        forecast_data = []
        for ticker in tickers:
            mu = row.get(f"mu_agg_{ticker}")
            sigma = row.get(f"sigma_agg_{ticker}")
            if mu is not None and sigma is not None:
                forecast_data.append({
                    "Ticker": ticker,
                    "μ (Expected)": f"{mu:.4f}",
                    "σ (Uncertainty)": f"{sigma:.4f}",
                })
        if forecast_data:
            st.dataframe(pd.DataFrame(forecast_data), hide_index=True)
        else:
            st.info("No forecast data available")
    
    st.markdown("---")
    
    col3, col4 = st.columns(2)
    
    with col3:
        st.markdown("#### Optimizer Trace")
        opt_data = {
            "Solver": row.get("solver", "N/A"),
            "Status": row.get("solver_status", "N/A"),
            "Objective": f"{row.get('objective_value', 0):.6f}" if row.get("objective_value") else "N/A",
            "Turnover": f"{row.get('turnover', 0):.2%}",
            "Gross Exposure": f"{row.get('gross_exposure', 1):.2f}",
            "Net Exposure": f"{row.get('net_exposure', 1):.2f}",
            "Ex-Ante Vol": f"{row.get('ex_ante_vol', 0):.2%}",
        }
        for key, val in opt_data.items():
            st.markdown(f"**{key}:** {val}")
        
        # Binding constraints
        binding = row.get("binding_constraints", "")
        if binding:
            st.markdown(f"**Binding Constraints:** {binding}")
        else:
            st.markdown("**Binding Constraints:** None")
    
    with col4:
        st.markdown("#### Stress Test")
        stress_passed = row.get("stress_passed", True)
        status_emoji = "✅" if stress_passed else "❌"
        st.markdown(f"**Status:** {status_emoji} {'Passed' if stress_passed else 'Failed'}")
        st.markdown(f"**Worst Scenario:** {row.get('worst_scenario', 'N/A')}")
        worst_loss = row.get("worst_loss")
        if worst_loss is not None:
            st.markdown(f"**Worst Loss:** {worst_loss:.2%}")
        st.markdown(f"**Repair Applied:** {'Yes' if row.get('repair_applied', False) else 'No'}")
    
    st.markdown("---")
    
    # Agent outputs section
    agent_regime = row.get("agent_regime")
    if agent_regime:
        st.markdown("#### 🤖 Agent Analysis")
        
        col5, col6 = st.columns(2)
        
        with col5:
            # Regime and advice
            regime_emoji = {
                "risk_on": "🟢",
                "risk_off": "🔴", 
                "high_vol": "🟡",
                "low_vol": "🔵",
                "normal": "⚪",
            }.get(agent_regime, "⚫")
            st.markdown(f"**Detected Regime:** {regime_emoji} {agent_regime}")
            
            aggregation_advice = row.get("agent_aggregation_advice", "")
            if aggregation_advice:
                st.markdown(f"**Aggregation Advice:** {aggregation_advice}")
            
            n_overrides = row.get("agent_n_constraint_overrides", 0)
            if n_overrides and n_overrides > 0:
                st.markdown(f"**Constraint Overrides:** {int(n_overrides)} suggested")
            else:
                st.markdown("**Constraint Overrides:** None")
        
        with col6:
            # Summary text
            agent_summary = row.get("agent_summary", "")
            if agent_summary:
                with st.expander("View Full Agent Summary", expanded=False):
                    st.text(agent_summary)
        
        st.markdown("---")
    
    # Realized return
    realized = row.get("realized_return")
    if realized is not None:
        color = "green" if realized > 0 else "red"
        st.markdown(f"#### Realized Next-Week Return: :{color}[{realized:.2%}]")


def main():
    st.set_page_config(
        page_title="Decision Trace Viewer",
        page_icon="📊",
        layout="wide",
    )
    
    st.title("📊 Decision Trace Viewer")
    st.markdown("Interactive exploration of backtest decision traces")
    
    # Sidebar for file selection
    st.sidebar.header("Data Source")
    
    # Try to get trace path from command line args
    default_path = ""
    if len(sys.argv) > 1:
        for i, arg in enumerate(sys.argv):
            if arg == "--trace-path" and i + 1 < len(sys.argv):
                default_path = sys.argv[i + 1]
    
    trace_path_str = st.sidebar.text_input(
        "Trace File Path",
        value=default_path,
        placeholder="artifacts/run_id/decision_trace.parquet",
    )
    
    # File uploader as alternative
    uploaded_file = st.sidebar.file_uploader(
        "Or upload trace file",
        type=["parquet", "csv"],
    )
    
    # Load data
    df = None
    run_dir = None
    
    if uploaded_file:
        try:
            if uploaded_file.name.endswith(".parquet"):
                df = pd.read_parquet(uploaded_file)
            else:
                df = pd.read_csv(uploaded_file, parse_dates=["date"])
            st.sidebar.success(f"Loaded {len(df)} records from upload")
        except Exception as e:
            st.sidebar.error(f"Error loading file: {e}")
    elif trace_path_str:
        trace_path = Path(trace_path_str)
        if trace_path.exists():
            try:
                df = load_trace_data(trace_path)
                run_dir = trace_path.parent
                st.sidebar.success(f"Loaded {len(df)} records")
            except Exception as e:
                st.sidebar.error(f"Error loading file: {e}")
        else:
            st.sidebar.warning("File not found")
    
    if df is None:
        st.info("👆 Enter a trace file path or upload a file to begin")
        
        # Show instructions
        st.markdown("""
        ## Getting Started
        
        1. Run a backtest with decision trace enabled:
           ```bash
           python -m src.main demo --config config/default.yaml --output-dir runs/demo
           ```
        
        2. Enter the path to the decision trace file:
           ```
           runs/demo/decision_trace.parquet
           ```
        
        3. Or upload the parquet/csv file directly
        """)
        return
    
    # Get metadata
    tickers = get_tickers_from_df(df)
    constraints = get_binding_constraints(df)
    
    # Load summary if available
    summary = None
    if run_dir:
        summary = load_summary(run_dir)
        if summary:
            st.sidebar.markdown("---")
            st.sidebar.markdown("**Summary Available**")
            st.sidebar.json(summary.get("date_range", {}))
    
    # Filters
    st.sidebar.header("Filters")
    
    # Date range
    min_date = df["date"].min().date()
    max_date = df["date"].max().date()
    date_range = st.sidebar.date_input(
        "Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )
    
    # Constraint filter
    constraint_options = ["All"] + constraints
    selected_constraint = st.sidebar.selectbox(
        "Binding Constraint",
        options=constraint_options,
    )
    
    # Stress filter
    stress_filter = st.sidebar.radio(
        "Stress Test Status",
        options=["All", "Passed", "Failed"],
    )
    
    # Agent regime filter
    regime_filter = "All"
    if "agent_regime" in df.columns:
        regime_options = ["All"] + sorted(df["agent_regime"].dropna().unique().tolist())
        regime_filter = st.sidebar.selectbox(
            "Agent Regime",
            options=regime_options,
        )
    
    # Apply filters
    filtered_df = filter_dataframe(
        df, date_range, None, selected_constraint, stress_filter
    )
    
    # Apply regime filter
    if regime_filter != "All" and "agent_regime" in filtered_df.columns:
        filtered_df = filtered_df[filtered_df["agent_regime"] == regime_filter]
    
    st.sidebar.markdown(f"**Showing:** {len(filtered_df)} / {len(df)} records")
    
    # Export button
    st.sidebar.markdown("---")
    st.sidebar.header("Export")
    
    export_format = st.sidebar.radio("Format", ["CSV", "Parquet"])
    if st.sidebar.button("Export Filtered Data"):
        if export_format == "CSV":
            csv = filtered_df.to_csv(index=False)
            st.sidebar.download_button(
                "Download CSV",
                csv,
                "filtered_trace.csv",
                "text/csv",
            )
        else:
            # For parquet, save to bytes
            import io
            buffer = io.BytesIO()
            filtered_df.to_parquet(buffer)
            st.sidebar.download_button(
                "Download Parquet",
                buffer.getvalue(),
                "filtered_trace.parquet",
                "application/octet-stream",
            )
    
    # Main content area
    tab1, tab2, tab3 = st.tabs(["📋 Overview", "🔍 Detail View", "📈 Analytics"])
    
    with tab1:
        st.markdown("### Filtered Records")
        
        # Summary stats
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Records", len(filtered_df))
        with col2:
            if "stress_passed" in filtered_df.columns:
                pass_rate = filtered_df["stress_passed"].mean() * 100
                st.metric("Stress Pass Rate", f"{pass_rate:.1f}%")
        with col3:
            if "turnover" in filtered_df.columns:
                avg_turnover = filtered_df["turnover"].mean()
                st.metric("Avg Turnover", f"{avg_turnover:.1%}")
        with col4:
            if "n_binding_constraints" in filtered_df.columns:
                avg_binding = filtered_df["n_binding_constraints"].mean()
                st.metric("Avg Binding Constraints", f"{avg_binding:.1f}")
        
        # Display table
        display_cols = ["date", "turnover", "gross_exposure", "net_exposure", 
                       "solver_status", "n_binding_constraints", "stress_passed", 
                       "agent_regime", "agent_n_constraint_overrides", "realized_return"]
        available_cols = [c for c in display_cols if c in filtered_df.columns]
        
        st.dataframe(
            filtered_df[available_cols].style.format({
                "turnover": "{:.2%}",
                "gross_exposure": "{:.2f}",
                "net_exposure": "{:.2f}",
                "realized_return": "{:.2%}",
            }),
            hide_index=True,
            use_container_width=True,
        )
    
    with tab2:
        st.markdown("### Rebalance Detail")
        
        # Date selector
        available_dates = filtered_df["date"].sort_values().dt.strftime("%Y-%m-%d").tolist()
        if available_dates:
            selected_date = st.selectbox("Select Rebalance Date", available_dates)
            
            if selected_date:
                row = filtered_df[filtered_df["date"].dt.strftime("%Y-%m-%d") == selected_date].iloc[0]
                display_rebalance_detail(row, tickers)
        else:
            st.info("No records match the current filters")
    
    with tab3:
        st.markdown("### Analytics")
        
        if len(filtered_df) > 1:
            col1, col2 = st.columns(2)
            
            with col1:
                # Turnover over time
                if "turnover" in filtered_df.columns:
                    st.markdown("#### Turnover Over Time")
                    st.line_chart(filtered_df.set_index("date")["turnover"])
            
            with col2:
                # Realized returns
                if "realized_return" in filtered_df.columns:
                    st.markdown("#### Realized Returns")
                    st.bar_chart(filtered_df.set_index("date")["realized_return"])
            
            # Binding constraints frequency
            if constraints:
                st.markdown("#### Binding Constraints Frequency")
                freq_data = {}
                for c in constraints:
                    count = filtered_df["binding_constraints"].fillna("").str.contains(c).sum()
                    freq_data[c] = count
                st.bar_chart(freq_data)
            
            # Agent regime frequency
            if "agent_regime" in filtered_df.columns:
                st.markdown("#### Agent Regime Distribution")
                regime_counts = filtered_df["agent_regime"].value_counts()
                st.bar_chart(regime_counts)
                
                # Regime over time
                st.markdown("#### Regime Over Time")
                regime_df = filtered_df[["date", "agent_regime"]].dropna()
                if len(regime_df) > 0:
                    # Create a color-coded timeline
                    regime_map = {"risk_on": 2, "normal": 1, "low_vol": 0, "high_vol": -1, "risk_off": -2}
                    regime_df["regime_value"] = regime_df["agent_regime"].map(regime_map).fillna(0)
                    st.line_chart(regime_df.set_index("date")["regime_value"])
                    st.caption("Regime scale: risk_on=2, normal=1, low_vol=0, high_vol=-1, risk_off=-2")
        else:
            st.info("Need multiple records for analytics")


if __name__ == "__main__":
    main()
