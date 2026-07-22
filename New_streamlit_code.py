# -*- coding: utf-8 -*-
"""
Crude Oil Price Prediction & Forecasting
Enhanced Streamlit Application
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from datetime import timedelta

#  Page Configuration 
st.set_page_config(page_title="Crude Oil Price Predictor", layout="wide")

#  Custom CSS
st.markdown("""
<style>
    /* Global font */
    html, body, [class*="css"] { font-family: 'Segoe UI', sans-serif; }

    /* Page title */
    h1 { color: #1a1a2e; letter-spacing: -0.5px; }

    /* Subheaders */
    h2, h3 { color: #16213e; border-bottom: 2px solid #e8e8e8; padding-bottom: 6px; }

    /* Metric cards */
    .metric-card {
        background: #f8f9fa;
        border: 1px solid #dee2e6;
        border-left: 4px solid #1f4e79;
        border-radius: 6px;
        padding: 16px 20px;
        margin-bottom: 12px;
    }
    .metric-label {
        font-size: 12px;
        font-weight: 600;
        color: #6c757d;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        margin-bottom: 4px;
    }
    .metric-value {
        font-size: 26px;
        font-weight: 700;
        color: #1a1a2e;
    }
    .metric-note {
        font-size: 12px;
        color: #6c757d;
        margin-top: 4px;
    }

    /* Prediction result box */
    .pred-result {
        background: #eaf4fb;
        border: 1px solid #aed6f1;
        border-left: 4px solid #2980b9;
        border-radius: 6px;
        padding: 16px 20px;
        margin-top: 12px;
    }
    .pred-result-label { font-size: 13px; color: #555; font-weight: 600; }
    .pred-result-value { font-size: 32px; font-weight: 700; color: #1a5276; }

    /* Section divider */
    .section-divider {
        border: none;
        border-top: 1px solid #dee2e6;
        margin: 32px 0 20px 0;
    }

    /* Intro paragraph */
    .intro-text { color: #555; font-size: 15px; margin-bottom: 24px; }

    /* Stat summary row */
    .stat-row { display: flex; gap: 16px; flex-wrap: wrap; margin-bottom: 20px; }
    .stat-item {
        flex: 1;
        min-width: 120px;
        background: #fff;
        border: 1px solid #dee2e6;
        border-radius: 6px;
        padding: 12px 16px;
        text-align: center;
    }
    .stat-item-label { font-size: 11px; color: #888; text-transform: uppercase; }
    .stat-item-value { font-size: 18px; font-weight: 700; color: #1a1a2e; }
</style>
""", unsafe_allow_html=True)

# Header
st.title("Crude Oil Price Prediction & Forecasting")
st.markdown('<p class="intro-text">Upload your historical crude oil dataset to train a Ridge Regression model, evaluate its performance, and generate future price forecasts.</p>', unsafe_allow_html=True)

#  File Upload 
uploaded_file = st.file_uploader("Upload Dataset (CSV)", type=["csv"])

if uploaded_file is not None:

    #  Load & Clean Data 
    df = pd.read_csv(uploaded_file)
    df.rename(columns={'Close/Last': 'closing'}, inplace=True)
    df.ffill(inplace=True)

    # Parse dates if present
    has_date = 'Date' in df.columns
    if has_date:
        df['Date'] = pd.to_datetime(df['Date'], infer_datetime_format=True)
        df = df.sort_values('Date').reset_index(drop=True)

    required_cols = ['Open', 'High', 'Low', 'Volume', 'closing']

    #  Section 1: Dataset Preview
    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
    st.subheader("1. Dataset Preview")

    preview_cols = ['Date'] + required_cols if has_date else required_cols
    st.dataframe(df[preview_cols].head(10), use_container_width=True)

    # Quick stats row
    if all(col in df.columns for col in required_cols):
        last_date = df['Date'].iloc[-1].strftime('%d %b %Y') if has_date else "N/A"
        first_date = df['Date'].iloc[0].strftime('%d %b %Y') if has_date else "N/A"

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Total Records", f"{len(df):,}")
        c2.metric("Date Range From", first_date)
        c3.metric("Date Range To", last_date)
        c4.metric("Avg Closing Price", f"${df['closing'].mean():.2f}")
        c5.metric("Price Std Dev", f"${df['closing'].std():.2f}")

    if all(col in df.columns for col in required_cols):

        #  Prepare Features & Labels 
        X = df[['Open', 'High', 'Low', 'Volume']]
        y = df['closing']

        train_size = int(len(df) * 0.8)
        X_train, X_test = X.iloc[:train_size], X.iloc[train_size:]
        y_train, y_test = y.iloc[:train_size], y.iloc[train_size:]

        #Train Ridge Regression 
        ridge = Ridge(alpha=1.0)
        ridge.fit(X_train, y_train)
        y_pred = ridge.predict(X_test)

        mae   = mean_absolute_error(y_test, y_pred)
        rmse  = np.sqrt(mean_squared_error(y_test, y_pred))
        r2    = r2_score(y_test, y_pred)
        mape  = np.mean(np.abs((y_test.values - y_pred) / y_test.values)) * 100

        #  Section 2: Model Evaluation 
        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
        st.subheader("2. Model Evaluation — Ridge Regression")
        st.write("The model was trained on 80% of the data and evaluated on the remaining 20% (test set).")

        m1, m2, m3, m4 = st.columns(4)

        m1.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Mean Absolute Error</div>
            <div class="metric-value">{mae:.4f}</div>
            <div class="metric-note">Avg absolute deviation from actual price</div>
        </div>""", unsafe_allow_html=True)

        m2.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Root Mean Squared Error</div>
            <div class="metric-value">{rmse:.4f}</div>
            <div class="metric-note">Penalises larger errors more heavily</div>
        </div>""", unsafe_allow_html=True)

        m3.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">R² Score</div>
            <div class="metric-value">{r2:.4f}</div>
            <div class="metric-note">Proportion of variance explained by the model</div>
        </div>""", unsafe_allow_html=True)

        m4.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">MAPE</div>
            <div class="metric-value">{mape:.2f}%</div>
            <div class="metric-note">Mean Absolute Percentage Error</div>
        </div>""", unsafe_allow_html=True)

        st.caption("Ridge Regression applies L2 regularisation, preventing overfitting and keeping the model stable across varying market conditions.")

        # Actual vs Predicted chart
        st.write("")
        fig, ax = plt.subplots(figsize=(12, 4))
        fig.patch.set_facecolor('#fafafa')
        ax.set_facecolor('#fafafa')

        test_dates = df['Date'].iloc[train_size:].values if has_date else range(len(y_test))

        ax.plot(test_dates, y_test.values, label="Actual Closing Price",
                color="#1f4e79", linewidth=1.6)
        ax.plot(test_dates, y_pred, label="Predicted Closing Price",
                color="#e07b39", linewidth=1.4, linestyle="--", alpha=0.9)

        ax.set_title("Actual vs Predicted Closing Price — Test Set", fontsize=13, fontweight='bold', pad=12)
        ax.set_xlabel("Date" if has_date else "Test Set Index", fontsize=11)
        ax.set_ylabel("Closing Price ", fontsize=11)
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('$%.0f'))
        ax.legend(frameon=True, fontsize=10)
        ax.grid(axis='y', linestyle='--', alpha=0.4)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        if has_date:
            fig.autofmt_xdate(rotation=30)

        st.pyplot(fig)
        plt.close(fig)

        # Section 3: Custom Prediction 
        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
        st.subheader("3. Predict a Custom Closing Price")
        st.write("Enter market feature values below. Defaults are pre-filled from the most recent record in the dataset.")

        p1, p2, p3, p4 = st.columns(4)
        open_val = p1.number_input("Open Price ",  value=float(df['Open'].iloc[-1]),   step=0.01, format="%.2f")
        high_val = p2.number_input("High Price ",  value=float(df['High'].iloc[-1]),   step=0.01, format="%.2f")
        low_val  = p3.number_input("Low Price ",   value=float(df['Low'].iloc[-1]),    step=0.01, format="%.2f")
        vol_val  = p4.number_input("Volume",            value=float(df['Volume'].iloc[-1]), step=1.0,  format="%.0f")

        if st.button("Predict Closing Price", type="primary"):
            input_df = pd.DataFrame([[open_val, high_val, low_val, vol_val]],
                                    columns=['Open', 'High', 'Low', 'Volume'])
            pred_close = ridge.predict(input_df)[0]
            st.markdown(f"""
            <div class="pred-result">
                <div class="pred-result-label">Predicted Closing Price</div>
                <div class="pred-result-value">${pred_close:.2f}</div>
            </div>""", unsafe_allow_html=True)

        #  Section 4: Future Forecasting 
        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
        st.subheader("4. Future Price Forecasting")
        st.write("The model uses the average of the last 7 trading days as the starting baseline and simulates realistic market volatility (±0.5%) for each future day.")

        forecast_days = st.slider("Number of days to forecast:", min_value=7, max_value=60, value=30)

        if st.button("Generate Forecast", type="primary"):

            # Build future predictions
            base_inputs = df[['Open', 'High', 'Low', 'Volume']].tail(7).mean().values
            future_predictions = []
            current_input = base_inputs.copy()

            for _ in range(forecast_days):
                curr_df = pd.DataFrame([current_input], columns=['Open', 'High', 'Low', 'Volume'])
                pred = ridge.predict(curr_df)[0]
                future_predictions.append(pred)
                current_input = current_input * (1 + np.random.normal(0, 0.005, 4))

            # Build future dates (skip weekends — trading days only)
            if has_date:
                last_known_date = df['Date'].iloc[-1]
                future_dates = []
                candidate = last_known_date + timedelta(days=1)
                while len(future_dates) < forecast_days:
                    if candidate.weekday() < 5:   # Mon–Fri only
                        future_dates.append(candidate)
                    candidate += timedelta(days=1)
            else:
                future_dates = [None] * forecast_days

            #Forecast Chart 
            historical = df['closing'].tail(100).values
            hist_dates = df['Date'].iloc[-100:].values if has_date else range(len(historical))

            fig2, ax2 = plt.subplots(figsize=(13, 5))
            fig2.patch.set_facecolor('#fafafa')
            ax2.set_facecolor('#fafafa')

            ax2.plot(hist_dates, historical,
                     label="Historical Close (Last 100 Trading Days)",
                     color="#1f4e79", linewidth=1.6)

            fut_x = future_dates if has_date else range(len(historical), len(historical) + forecast_days)
            ax2.plot(fut_x, future_predictions,
                     label=f"{forecast_days}-Day Forecast",
                     color="#27ae60", linewidth=1.6, linestyle="--")

            # Shade the forecast region
            ax2.axvspan(fut_x[0], fut_x[-1], alpha=0.05, color='#27ae60')

            ax2.set_title(f"Crude Oil Closing Price — Historical & {forecast_days}-Day Forecast",
                          fontsize=13, fontweight='bold', pad=12)
            ax2.set_xlabel("Date" if has_date else "Days", fontsize=11)
            ax2.set_ylabel("Closing Price", fontsize=11)
            ax2.yaxis.set_major_formatter(mticker.FormatStrFormatter('$%.0f'))
            ax2.legend(frameon=True, fontsize=10)
            ax2.grid(axis='y', linestyle='--', alpha=0.4)
            ax2.spines['top'].set_visible(False)
            ax2.spines['right'].set_visible(False)
            if has_date:
                fig2.autofmt_xdate(rotation=30)

            st.pyplot(fig2)
            plt.close(fig2)

            #  Forecast Table 
            st.write("")
            st.write("**Forecasted Values Table**")

            if has_date:
                forecast_df = pd.DataFrame({
                    "Day":                    [f"Day {i+1}" for i in range(forecast_days)],
                    "Date":                   [d.strftime('%d %b %Y') for d in future_dates],
                    "Weekday":                [d.strftime('%A') for d in future_dates],
                    "Predicted Closing Price ": [f"${val:.2f}" for val in future_predictions],
                    "Change from Previous Day ": (
                        ["—"] + [
                            f"+{(future_predictions[i] - future_predictions[i-1]):.2f}"
                            if future_predictions[i] >= future_predictions[i-1]
                            else f"{(future_predictions[i] - future_predictions[i-1]):.2f}"
                            for i in range(1, forecast_days)
                        ]
                    )
                })
            else:
                forecast_df = pd.DataFrame({
                    "Day":                    [f"Day {i+1}" for i in range(forecast_days)],
                    "Predicted Closing Price ": [f"${val:.2f}" for val in future_predictions],
                    "Change from Previous Day ": (
                        ["—"] + [
                            f"+{(future_predictions[i] - future_predictions[i-1]):.2f}"
                            if future_predictions[i] >= future_predictions[i-1]
                            else f"{(future_predictions[i] - future_predictions[i-1]):.2f}"
                            for i in range(1, forecast_days)
                        ]
                    )
                })

            st.dataframe(forecast_df, use_container_width=True, hide_index=True)

            # Summary stats below the table
            avg_f  = np.mean(future_predictions)
            min_f  = np.min(future_predictions)
            max_f  = np.max(future_predictions)
            rng_f  = max_f - min_f

            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Average Forecast Price", f"${avg_f:.2f}")
            s2.metric("Minimum Forecast Price", f"${min_f:.2f}")
            s3.metric("Maximum Forecast Price", f"${max_f:.2f}")
            s4.metric("Forecast Price Range",   f"${rng_f:.2f}")

    else:
        st.error(f"Missing required columns. The dataset must contain: {', '.join(required_cols)}")