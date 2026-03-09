import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping


LOOKBACK = 132  # ~1 solar cycle

def scale_data(train_vals, test_vals):
    scaler = MinMaxScaler()
    train_scaled = scaler.fit_transform(train_vals.reshape(-1, 1))
    test_scaled = scaler.transform(test_vals.reshape(-1, 1))
    return train_scaled, test_scaled, scaler

def make_sequences(data, lookback=LOOKBACK):
    X, y = [], []
    for i in range(lookback, len(data)):
        X.append(data[i - lookback:i, 0])
        y.append(data[i, 0])
    return np.array(X), np.array(y)

def build_lstm(lookback=LOOKBACK):
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(lookback, 1)),
        Dropout(0.2),
        LSTM(32),
        Dropout(0.2),
        Dense(1)
    ])
    model.compile(optimizer="adam", loss="mse")
    return model

def train_lstm(train_vals, epochs=50, batch_size=32):
    train_scaled, _, scaler = scale_data(train_vals, train_vals)

    X_train, y_train = make_sequences(train_scaled)
    X_train = X_train.reshape(-1, LOOKBACK, 1)

    model = build_lstm()
    es = EarlyStopping(patience=10, restore_best_weights=True)
    model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size,
              validation_split=0.1, callbacks=[es], verbose=0)
    return model, scaler

def rolling_forecast(model, train_vals, test_vals, scaler):
    all_vals = np.concatenate([train_vals, test_vals])
    all_scaled = scaler.transform(all_vals.reshape(-1, 1))

    preds = []
    for i in range(len(train_vals), len(all_vals)):
        seq = all_scaled[i - LOOKBACK:i].reshape(1, LOOKBACK, 1)
        pred = model.predict(seq, verbose=0)[0, 0]
        preds.append(pred)

    preds = scaler.inverse_transform(np.array(preds).reshape(-1, 1)).flatten()
    return np.clip(preds, 0, None)

def evaluate(actual, predicted, model_name="LSTM"):
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mape = np.mean(np.abs((actual - predicted) / (actual + 1e-8))) * 100
    print(f"{model_name:20s} | MAE: {mae:.2f} | RMSE: {rmse:.2f} | MAPE: {mape:.2f}%")
    return {"model": model_name, "MAE": mae, "RMSE": rmse, "MAPE": mape}

if __name__ == "__main__":
    import sys
    sys.path.append("src")
    from preprocessing import load_data, clean_data, train_test_split

    df = clean_data(load_data())
    train, test = train_test_split(df)

    train_vals = train["sunspot_number"].values.astype(float)
    test_vals = test["sunspot_number"].values.astype(float)

    print("Training LSTM...")
    model, scaler = train_lstm(train_vals)
    preds = rolling_forecast(model, train_vals, test_vals, scaler)
    evaluate(test_vals, preds, "LSTM")
