import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.stattools import acf, pacf
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")


def suggest_arima_order(series, max_lags=40, plot=True):
    acf_vals = acf(series.dropna(), nlags=max_lags, alpha=0.05)
    pacf_vals = pacf(series.dropna(), nlags=max_lags, alpha=0.05)

    acf_vals_arr = acf_vals[0]
    acf_ci = acf_vals[1]
    pacf_vals_arr = pacf_vals[0]
    pacf_ci = pacf_vals[1]

    conf_bound_acf = 1.96 / np.sqrt(len(series))
    conf_bound_pacf = 1.96 / np.sqrt(len(series))

    # q = last lag where ACF is significant (for MA order)
    acf_sig = np.where(np.abs(acf_vals_arr[1:]) > conf_bound_acf)[0]
    q = int(acf_sig[-1]) + 1 if len(acf_sig) > 0 else 1
    q = min(q, 5)

    # p = last lag where PACF is significant (for AR order)
    pacf_sig = np.where(np.abs(pacf_vals_arr[1:]) > conf_bound_pacf)[0]
    p = int(pacf_sig[-1]) + 1 if len(pacf_sig) > 0 else 1
    p = min(p, 5)

    if plot:
        fig, axes = plt.subplots(1, 2, figsize=(14, 4))
        plot_acf(series, lags=max_lags, ax=axes[0], color='steelblue')
        axes[0].set_title(f'ACF — suggested q = {q}')
        axes[0].axhline(conf_bound_acf, color='red', linestyle='--', alpha=0.5)
        axes[0].axhline(-conf_bound_acf, color='red', linestyle='--', alpha=0.5)

        plot_pacf(series, lags=max_lags, ax=axes[1], color='steelblue')
        axes[1].set_title(f'PACF — suggested p = {p}')
        axes[1].axhline(conf_bound_pacf, color='red', linestyle='--', alpha=0.5)
        axes[1].axhline(-conf_bound_pacf, color='red', linestyle='--', alpha=0.5)

        plt.suptitle('ACF / PACF on first-differenced series', fontsize=11)
        plt.tight_layout()
        plt.show()

    print(f'Suggested ARIMA order: p={p}, d=1, q={q}')
    return p, 1, q


def suggest_seasonal_order(series, period=132, plot=True):
    series = series.dropna()
    conf = 1.96 / np.sqrt(len(series))
    max_acf_lags = min(period * 2, len(series) // 2 - 1)
    max_pacf_lags = min(period + 10, len(series) // 2 - 1)

    acf_vals = np.atleast_1d(acf(series, nlags=max_acf_lags, alpha=0.05)[0])
    pacf_vals = np.atleast_1d(pacf(series, nlags=max_pacf_lags)[0])

    seasonal_lags = np.arange(period, max_acf_lags + 1, period, dtype=int)
    P, Q = 0, 0

    for lag in seasonal_lags:
        if lag < len(acf_vals) and abs(acf_vals[lag]) > conf:
            Q = 1
            break

    for lag in seasonal_lags:
        if lag < len(pacf_vals) and abs(pacf_vals[lag]) > conf:
            P = 1
            break

    if plot:
        lags_to_show = min(period * 2, len(series) // 2 - 1)
        fig, ax = plt.subplots(figsize=(14, 4))
        plot_acf(series, lags=lags_to_show, ax=ax, color='steelblue')
        ax.axvline(period, color='red', linestyle='--', alpha=0.7, label=f'Seasonal period ({period})')
        ax.set_title(f'ACF up to {lags_to_show} lags — checking seasonal spikes at multiples of {period}')
        ax.legend()
        plt.tight_layout()
        plt.show()

    print(f'Suggested seasonal order: P={P}, D=0, Q={Q}, s={period}')
    return P, 0, Q, period


def fit_arima(train, order):
    model = ARIMA(train, order=order)
    return model.fit()

def fit_sarima(train, order, seasonal_order):
    model = SARIMAX(train, order=order, seasonal_order=seasonal_order,
                    enforce_stationarity=False, enforce_invertibility=False)
    return model.fit(disp=False)

def fit_holt_winters(train, seasonal_periods=132):
    model = ExponentialSmoothing(
        train, trend="add", seasonal="add", seasonal_periods=seasonal_periods
    )
    return model.fit(optimized=True)

def forecast_arima(fitted, steps):
    return np.clip(fitted.forecast(steps=steps), 0, None)

def forecast_hw(fitted, steps):
    return np.clip(fitted.forecast(steps), 0, None)

def compute_metrics(actual, predicted, model_name):
    mae  = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mape = np.mean(np.abs((actual - predicted) / (actual + 1e-8))) * 100
    print(f'{model_name:25s} | MAE={mae:.2f} | RMSE={rmse:.2f} | MAPE={mape:.2f}%')
    return {"model": model_name, "MAE": round(mae, 3), "RMSE": round(rmse, 3), "MAPE": round(mape, 3)}

def plot_forecast(test_index, actual, predicted, model_name, train_tail=None, train_index=None):
    fig, axes = plt.subplots(2, 1, figsize=(14, 7))

    if train_tail is not None and train_index is not None:
        axes[0].plot(train_index, train_tail, color='gray', linewidth=0.8, label='Train (last 3 years)')
    axes[0].plot(test_index, actual, color='steelblue', linewidth=1.5, label='Actual')
    axes[0].plot(test_index, predicted, color='tomato', linestyle='--', linewidth=1.5, label=model_name)
    axes[0].set_title(f'{model_name} — Forecast vs Actual')
    axes[0].set_ylabel('Sunspot Number')
    axes[0].legend()

    residuals = actual - predicted
    axes[1].bar(test_index, residuals, color=['tomato' if r < 0 else 'steelblue' for r in residuals],
                width=20, alpha=0.7)
    axes[1].axhline(0, color='black', linewidth=0.8)
    axes[1].set_title('Residuals (Actual − Predicted)')
    axes[1].set_ylabel('Residual')
    axes[1].set_xlabel('Date')

    plt.tight_layout()
    plt.show()
