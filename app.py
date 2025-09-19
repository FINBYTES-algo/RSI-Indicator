from flask import Flask, jsonify, request
from flask_cors import CORS
import pandas as pd
import os
import numpy as np
import requests
from pydantic import BaseModel, validator
from typing import List, Optional
from datetime import datetime

# Create Flask app
app = Flask(__name__)

# Enable CORS for all routes
CORS(app)

# Pydantic model for stock data with RSI
class StockData(BaseModel):
    Date: str
    Open: Optional[float]
    High: Optional[float]
    Low: Optional[float]
    Close: Optional[float]
    Volume: Optional[float]
    Price_Change: Optional[float]
    Gain: Optional[float]
    Loss: Optional[float]
    Avg_Gain: Optional[float]
    Avg_Loss: Optional[float]
    RS: Optional[float]
    RSI: Optional[float]
    RSI_Signal: Optional[str]  # Overbought/Oversold/Neutral signal

    @validator('*', pre=True, allow_reuse=True)
    def replace_nan_with_none(cls, v):
        if pd.isna(v):
            return None
        return v

def calculate_rsi_signal(rsi_value):
    """
    Generate RSI trading signals
    """
    if rsi_value is None:
        return "Neutral"
    
    if rsi_value >= 70:
        return "Overbought"
    elif rsi_value <= 30:
        return "Oversold"
    else:
        return "Neutral"

def fetch_data_from_api(symbol, interval, start_date, end_date):
    """
    Fetch data from the new OHLC API endpoint
    """
    url = "https://ohlca-date-api-331576355022.us-central1.run.app/"
    params = {
        'symbol': symbol,
        'interval': interval,
        'start_date': start_date,
        'end_date': end_date
    }
    
    try:
        response = requests.get(url, params=params, timeout=30)
        response.raise_for_status()
        
        data = response.json()
        
        # The API returns a dictionary with a "data" key containing the list of OHLC objects
        if isinstance(data, dict) and 'data' in data and isinstance(data['data'], list):
            # Convert the list of dictionaries to DataFrame
            df = pd.DataFrame(data['data'])
            
            # Rename columns to match our expected format (lowercase to proper case)
            column_mapping = {
                'open': 'Open',
                'high': 'High',
                'low': 'Low',
                'close': 'Close',
                'volume': 'Volume',
                'date': 'Date'
            }
            df = df.rename(columns=column_mapping)
            
            # Convert date string to datetime and set as index
            df['Date'] = pd.to_datetime(df['Date'])
            df = df.set_index('Date')
            
            # Convert numeric columns to float
            numeric_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
            for col in numeric_columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
            
            # Sort by date to ensure chronological order
            df = df.sort_index()
            
            return df
            
        else:
            raise ValueError("Unexpected API response format. Expected dictionary with 'data' key containing list.")
            
    except requests.exceptions.RequestException as e:
        raise Exception(f"API request failed: {str(e)}")
    except ValueError as e:
        raise Exception(f"API response parsing failed: {str(e)}")
    except Exception as e:
        raise Exception(f"Unexpected error: {str(e)}")

def calculate_rsi(data, period=14):
    """
    Calculate RSI (Relative Strength Index) with enhanced features
    """
    # Calculate price change
    data['Price_Change'] = data['Close'].diff()
    
    # Separate gains and losses
    data['Gain'] = np.where(data['Price_Change'] > 0, data['Price_Change'], 0)
    data['Loss'] = np.where(data['Price_Change'] < 0, abs(data['Price_Change']), 0)
    
    # Calculate average gains and losses using EMA
    data['Avg_Gain'] = data['Gain'].ewm(span=period, adjust=False).mean()
    data['Avg_Loss'] = data['Loss'].ewm(span=period, adjust=False).mean()
    
    # Calculate Relative Strength (RS)
    data['RS'] = data['Avg_Gain'] / data['Avg_Loss']
    
    # Calculate RSI
    data['RSI'] = 100 - (100 / (1 + data['RS']))
    
    # Generate trading signals
    data['RSI_Signal'] = data['RSI'].apply(calculate_rsi_signal)
    
    return data

def process_data(data, rsi_period=14):
    """
    Process the data by calculating RSI indicators
    """
    try:
        # Make sure we're working with a DataFrame
        if not isinstance(data, pd.DataFrame):
            raise ValueError("Expected DataFrame for processing")
        
        # Calculate RSI only if we have enough data points
        if len(data) < rsi_period + 1:
            raise ValueError(f"Insufficient data points for RSI calculation (need at least {rsi_period + 1})")
        
        # Calculate RSI indicators
        data = calculate_rsi(data, rsi_period)

        # Reset index to move Date to a column
        data = data.reset_index()

        # Clean column names
        data.columns = [str(col) for col in data.columns]
        data['Date'] = data['Date'].astype(str)

        # Replace NaN values with None for JSON serialization
        data = data.replace({np.nan: None})

        return data
        
    except Exception as e:
        raise Exception(f"Data processing failed: {str(e)}")

@app.route('/')
def home():
    return "Welcome to the Stock Data API with RSI. Access data at /data?symbol=<SYMBOL>&interval=<INTERVAL>&start=<YYYY-MM-DD>&end=<YYYY-MM-DD>&period=<RSI_PERIOD>(eg:/data?symbol=AAPL&interval=1d&start=2025-01-01&end=2025-03-31)"

@app.route('/data')
def serve_data():
    # Get query parameters
    symbol = request.args.get('symbol', default='AAPL', type=str)
    interval = request.args.get('interval', default='1d', type=str)
    start_date = request.args.get('start', default='2024-01-01', type=str)
    end_date = request.args.get('end', default='2024-01-31', type=str)
    rsi_period = request.args.get('period', default=14, type=int)

    # Validate parameters
    if not symbol or not interval:
        return jsonify({'error': 'Symbol and interval are required parameters'}), 400

    if rsi_period < 2:
        return jsonify({'error': 'RSI period must be at least 2'}), 400

    try:
        datetime.strptime(start_date, '%Y-%m-%d')
        datetime.strptime(end_date, '%Y-%m-%d')
    except ValueError:
        return jsonify({'error': 'Invalid date format. Use YYYY-MM-DD'}), 400

    try:
        # Fetch data from API
        print(f"Fetching data for {symbol} from {start_date} to {end_date}")
        raw_data = fetch_data_from_api(symbol, interval, start_date, end_date)
        
        # Check if data is empty
        if raw_data.empty:
            return jsonify({'error': 'No data found for the given parameters'}), 404
        
        print(f"Successfully fetched {len(raw_data)} data points")
        
        # Process data (calculate RSI)
        processed_data = process_data(raw_data, rsi_period)
        
        # Validate and return data
        validated_data = [StockData(**row).dict() for row in processed_data.to_dict(orient='records')]
        return jsonify(validated_data)
        
    except Exception as e:
        print(f"Error: {str(e)}")
        return jsonify({'error': str(e)}), 400

@app.route('/rsi-signals')
def rsi_signals():
    """
    Additional endpoint to get only RSI trading signals
    """
    symbol = request.args.get('symbol', default='AAPL', type=str)
    interval = request.args.get('interval', default='1d', type=str)
    start_date = request.args.get('start', default='2024-01-01', type=str)
    end_date = request.args.get('end', default='2024-01-31', type=str)
    rsi_period = request.args.get('period', default=14, type=int)

    try:
        raw_data = fetch_data_from_api(symbol, interval, start_date, end_date)
        
        if raw_data.empty:
            return jsonify({'error': 'No data found'}), 404
        
        data_with_rsi = calculate_rsi(raw_data, rsi_period)
        data_with_rsi = data_with_rsi.reset_index()
        
        # Return only RSI-related data and signals
        rsi_data = data_with_rsi[['Date', 'Close', 'RSI', 'RSI_Signal']]
        rsi_data['Date'] = rsi_data['Date'].astype(str)
        rsi_data = rsi_data.replace({np.nan: None})
        
        return jsonify(rsi_data.to_dict(orient='records'))
        
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/rsi-analysis')
def rsi_analysis():
    """
    Endpoint for comprehensive RSI analysis
    """
    symbol = request.args.get('symbol', default='AAPL', type=str)
    interval = request.args.get('interval', default='1d', type=str)
    start_date = request.args.get('start', default='2024-01-01', type=str)
    end_date = request.args.get('end', default='2024-01-31', type=str)
    rsi_period = request.args.get('period', default=14, type=int)

    try:
        raw_data = fetch_data_from_api(symbol, interval, start_date, end_date)
        
        if raw_data.empty:
            return jsonify({'error': 'No data found'}), 404
        
        data_with_rsi = calculate_rsi(raw_data, rsi_period)
        
        # Calculate RSI statistics
        latest_rsi = data_with_rsi['RSI'].iloc[-1] if not data_with_rsi.empty else None
        rsi_mean = data_with_rsi['RSI'].mean() if len(data_with_rsi) > 0 else None
        rsi_std = data_with_rsi['RSI'].std() if len(data_with_rsi) > 1 else None
        
        # Count signals
        signal_counts = data_with_rsi['RSI_Signal'].value_counts().to_dict()
        
        analysis = {
            'symbol': symbol,
            'period': f'{rsi_period} days',
            'latest_rsi': latest_rsi,
            'rsi_mean': rsi_mean,
            'rsi_std': rsi_std,
            'signal_counts': signal_counts,
            'total_data_points': len(data_with_rsi)
        }
        
        return jsonify(analysis)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 8080))
    app.run(host='0.0.0.0', port=port, debug=True)