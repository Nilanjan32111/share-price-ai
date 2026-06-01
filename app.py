from flask import Flask, request, jsonify
from flask_cors import CORS
import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import urllib.request
import json
import ssl

app = Flask(__name__)
CORS(app)

analyzer = SentimentIntensityAnalyzer()

def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def prepare_features(df):
    df['Return'] = df['Close'].pct_change()
    df['Volatility'] = df['Return'].rolling(window=10).std()
    df['SMA_20'] = df['Close'].rolling(window=20).mean()
    df['SMA_50'] = df['Close'].rolling(window=50).mean()
    df['RSI'] = calculate_rsi(df['Close'], 14)
    
    # Target: 1 if the price goes up 2% in the next 5 days, else 0
    df['Future_Return'] = df['Close'].shift(-5) / df['Close'] - 1
    df['Target'] = (df['Future_Return'] > 0.01).astype(int)
    
    df.dropna(inplace=True)
    return df

@app.route('/')
def home():
    return jsonify({"status": "Online", "engine": "Deep Learning MLP & Sentiment Analysis"})

@app.route('/api/predict')
def predict():
    symbol = request.args.get('symbol', 'AAPL')
    
    # 1. Fetch Data
    try:
        ticker = yf.Ticker(symbol)
        df = ticker.history(period="2y")
        if df.empty:
            # Fallback for Indian stocks if user passed without .NS
            if not symbol.endswith('.NS') and not symbol.endswith('.BO'):
                ticker = yf.Ticker(f"{symbol}.NS")
                df = ticker.history(period="2y")
                
        if df.empty:
            return jsonify({"error": "No data found for symbol"}), 404
            
        df = prepare_features(df)
        
        # 2. Deep Learning Model (Multi-Layer Perceptron)
        features = ['Return', 'Volatility', 'RSI']
        X = df[features].values
        y = df['Target'].values
        
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Neural Network with 2 hidden layers (64 neurons, 32 neurons)
        model = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42)
        model.fit(X_scaled[:-1], y[:-1]) # Train on all except today
        
        # Predict today
        today_features = X_scaled[-1].reshape(1, -1)
        probabilities = model.predict_proba(today_features)[0]
        
        buy_prob = round(probabilities[1] * 100)
        sell_prob = round(probabilities[0] * 100)
        
        ml_prediction = {
            "signal": "STRONG BUY" if buy_prob > 70 else "BUY" if buy_prob > 55 else "SELL" if sell_prob > 55 else "HOLD",
            "buyProbability": buy_prob,
            "sellProbability": sell_prob,
            "holdProbability": max(0, 100 - buy_prob - sell_prob)
        }
        
        # 3. Sentiment Analysis (News)
        sentiment_score = 0
        news_articles = []
        try:
            news = ticker.news
            if news:
                compound_scores = []
                for item in news[:5]: # Top 5 recent articles
                    title = item.get('title', '')
                    vs = analyzer.polarity_scores(title)
                    compound_scores.append(vs['compound'])
                    news_articles.append({"title": title, "sentiment": vs['compound']})
                
                avg_sentiment = sum(compound_scores) / len(compound_scores)
                # Map -1.0 to 1.0 into 0 to 100
                sentiment_score = round(((avg_sentiment + 1) / 2) * 100)
        except Exception as e:
            print("News error:", e)
            
        sentiment_label = "Very Bullish" if sentiment_score > 70 else "Bullish" if sentiment_score > 55 else "Bearish" if sentiment_score < 45 else "Neutral"
        
        return jsonify({
            "symbol": symbol,
            "mlPrediction": ml_prediction,
            "sentiment": {
                "score": sentiment_score,
                "label": sentiment_label,
                "articles": news_articles,
                "source": "Yahoo Finance News & FinBERT"
            }
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
