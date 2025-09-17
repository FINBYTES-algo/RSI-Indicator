from flask import Flask, jsonify, request
from flask_cors import CORS
import requests
import pandas as pd
import os
import numpy as np
from pydantic import BaseModel, validator
from typing import List, Optional
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create Flask app
app = Flask(__name__)

# Enable CORS for all routes
CORS(app)

# Pydantic model for RSI data
class RSIData(BaseModel):
    Date: str
    Open: Optional[float]
    High: Optional[float]
    Low: Optional[float]
    Close: Optional[float]
    Volume: Optional[float]
    RSI: Optional[float]
    RSI_Signal: Optional[str]
    Price_Change: Optional[float]
    Price_Change_Percent: Optional[float]

    @validator('*', pre=True, allow_reuse=True)
    def replace_nan_with_none(cls, v):
        if pd.isna(v):
            return None
        return v

def calculate_rsi(data, period=14):
    """Calculate Relative Strength Index (RSI)"""
    try:
        delta = data['Close'].diff()
        gain = (delta.where(delta > 0, 0)).fillna(0)
        loss = (-delta.where(delta < 0, 0)).fillna(0)
        
        avg_gain = gain.rolling(window=period).mean()
        avg_loss = loss.rolling(window=period).mean()
        
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    except Exception as e:
        logger.error(f"RSI calculation error: {e}")
        return pd.Series([None] * len(data))

def generate_rsi_signals(rsi_series):
    """Generate RSI trading signals"""
    signals = []
    for rsi in rsi_series:
        if rsi is None or pd.isna(rsi):
            signals.append(None)
        elif rsi >= 70:
            signals.append('Overbought')
        elif rsi <= 30:
            signals.append('Oversold')
        else:
            signals.append('Neutral')
    return signals

def calculate_price_changes(data):
    """Calculate price change and percentage change"""
    data['Price_Change'] = data['Close'].diff()
    data['Price_Change_Percent'] = (data['Close'].pct_change() * 100).round(2)
    return data

def fetch_data_from_api(symbol, interval='5m', period='1d'):
    """Fetch data from external stock API"""
    base_url = "https://stock-api-331576355022.us-central1.run.app/"
    params = {'symbol': symbol, 'interval': interval, 'period': period}
    
    try:
        logger.info(f"Fetching data for {symbol} from external API")
        response = requests.get(base_url, params=params, timeout=30)
        response.raise_for_status()
        data = response.json()
        
        if isinstance(data, dict) and 'data' in data:
            records = data['data']
        elif isinstance(data, list):
            records = data
        elif isinstance(data, dict) and 'results' in data:
            records = data['results']
        else:
            records = data
        
        df = pd.DataFrame(records)
        
        # Process date column
        date_columns = ['timestamp', 'date', 'time', 'datetime']
        for col in date_columns:
            if col in df.columns:
                if col == 'timestamp' and df[col].dtype == 'int64':
                    df['Date'] = pd.to_datetime(df[col], unit='ms')
                else:
                    df['Date'] = pd.to_datetime(df[col])
                break
        else:
            df['Date'] = pd.to_datetime(df.index)
        
        df.set_index('Date', inplace=True)
        
        # Map and normalize columns
        column_mapping = {
            'open': 'Open', 'high': 'High', 'low': 'Low',
            'close': 'Close', 'volume': 'Volume',
            'o': 'Open', 'h': 'High', 'l': 'Low', 'c': 'Close', 'v': 'Volume'
        }
        
        for old_col, new_col in column_mapping.items():
            if old_col in df.columns:
                df[new_col] = pd.to_numeric(df[old_col], errors='coerce')
        
        required_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
        for col in required_columns:
            if col not in df.columns:
                df[col] = np.nan
        
        return df[required_columns].sort_index()
        
    except requests.exceptions.RequestException as e:
        logger.error(f"API request failed: {e}")
        raise Exception(f"Failed to fetch data: {str(e)}")
    except Exception as e:
        logger.error(f"Data processing error: {e}")
        raise Exception(f"Data processing failed: {str(e)}")

def process_rsi_data(data, rsi_period=14):
    """Process data and calculate RSI indicators"""
    try:
        data = calculate_price_changes(data)
        data['RSI'] = calculate_rsi(data, rsi_period)
        data['RSI_Signal'] = generate_rsi_signals(data['RSI'])
        
        data = data.reset_index()
        data.columns = [str(col) for col in data.columns]
        data['Date'] = data['Date'].astype(str)
        
        return data.replace({np.nan: None})
    except Exception as e:
        logger.error(f"RSI processing error: {e}")
        raise

@app.route('/')
def home():
    return "Welcome to the Stock Data API. Access RSI data at /rsidata?symbol=<SYMBOL>&interval=<INTERVAL>&period=<PERIOD>(eg:/rsidata?symbol=AAPL&interval=5m&period=1d)"

@app.route('/rsidata')
def serve_rsi_data():
    try:
        symbol = request.args.get('symbol', 'AAPL')
        interval = request.args.get('interval', '5m')
        period = request.args.get('period', '1d')
        rsi_period = int(request.args.get('rsi_period', 14))
        
        if not symbol:
            return jsonify({'error': 'Symbol parameter is required'}), 400
        if rsi_period < 1:
            return jsonify({'error': 'RSI period must be at least 1'}), 400
        
        raw_data = fetch_data_from_api(symbol, interval, period)
        if raw_data.empty:
            return jsonify({'error': 'No data available for the given parameters'}), 404
        
        processed_data = process_rsi_data(raw_data, rsi_period)
        validated_data = [RSIData(**row).dict() for row in processed_data.to_dict(orient='records')]
        
        logger.info(f"Successfully processed RSI data for {symbol}")
        return jsonify(validated_data)
        
    except Exception as e:
        logger.error(f"Error in serve_rsi_data: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/health')
def health_check():
    return jsonify({
        'status': 'healthy',
        'service': 'RSI Stock API',
        'timestamp': pd.Timestamp.now().isoformat()
    })

# Gunicorn entry point
if __name__ == '__main__':
    port = int(os.environ.get('PORT', 8080))
    host = os.environ.get('HOST', '0.0.0.0')
    debug = os.environ.get('FLASK_ENV', 'production') == 'development'
    
    logger.info(f"Starting RSI API server on {host}:{port}")
    app.run(host=host, port=port, debug=debug, threaded=True)