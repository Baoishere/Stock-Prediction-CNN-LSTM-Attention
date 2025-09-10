import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import plotly.graph_objects as go
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
from datetime import datetime, timedelta
import plotly.express as px

# Define TimeAttention layer
class TimeAttention(tf.keras.layers.Layer):
    def __init__(self, **kwargs):
        super(TimeAttention, self).__init__(**kwargs)

    def build(self, input_shape):
        # input_shape: (batch, timesteps, features)
        self.att_dense = tf.keras.layers.Dense(1)  # Tạo trọng số điểm cho từng timestep
        super(TimeAttention, self).build(input_shape)

    def call(self, inputs, mask=None):
        # inputs: (batch, timesteps, features)
        score = self.att_dense(tf.nn.tanh(inputs))  # Tính điểm attention cho từng timestep
        weights = tf.nn.softmax(score, axis=1)      # Chuẩn hóa điểm thành trọng số
        output = inputs * weights                    # Nhân trọng số với input
        return output

# Register the custom layer
tf.keras.utils.get_custom_objects()['TimeAttention'] = TimeAttention

# Load AAPL data first
@st.cache_data
def load_data():
    data = pd.read_csv("AAPL_2010_to_now.csv")
    data['Date'] = pd.to_datetime(data['Date'])
    return data

# Load data
data = load_data()

# Preprocess data for models
WINDOW_SIZE = 60
scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(data.iloc[:, 1:])  # Scale all features except Date

# Prepare input for models
X = []
for i in range(WINDOW_SIZE, len(scaled_data)):
    X.append(scaled_data[i-WINDOW_SIZE:i])
X = np.array(X)

# Load pre-trained models with custom layer
with tf.keras.utils.custom_object_scope({'TimeAttention': TimeAttention}):
    model_5d = load_model("model_sma5.h5", compile=False)
    model_21d = load_model("model_sma21.h5", compile=False)

# Make predictions
predictions_5d = model_5d.predict(X)
predictions_21d = model_21d.predict(X)

# Predict next day trend
last_window = scaled_data[-WINDOW_SIZE:]
last_window = np.expand_dims(last_window, axis=0)
next_pred_5d = model_5d.predict(last_window)[0][0]
next_pred_21d = model_21d.predict(last_window)[0][0]

next_trend = "Tăng" if next_pred_5d > next_pred_21d else "Giảm"

# Streamlit app configuration
st.set_page_config(
    page_title="Apple Stock Price Prediction",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Main title with custom styling
st.markdown("""
    <style>
    .main-title {
        font-size: 42px;
        font-weight: bold;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 30px;
    }
    .subtitle {
        font-size: 24px;
        color: #424242;
        text-align: center;
        margin-bottom: 50px;
    }
    .prediction-box {
        padding: 20px;
        border-radius: 10px;
        margin: 10px;
        text-align: center;
    }
    .up-trend {
        background-color: #C8E6C9;
        border: 2px solid #4CAF50;
    }
    .down-trend {
        background-color: #FFCDD2;
        border: 2px solid #F44336;
    }
    </style>
    """, unsafe_allow_html=True)

st.markdown('<h2 class="main-title">🍎 Dự đoán giá cổ phiếu Apple</h2>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Mô hình Deep Learning với CNN + LSTM + Attention</p>', unsafe_allow_html=True)

# Sidebar configuration
st.sidebar.image("https://upload.wikimedia.org/wikipedia/commons/f/fa/Apple_logo_black.svg", width=100)
st.sidebar.title("Cấu hình")

# Load AAPL data
@st.cache_data
def load_data():
    data = pd.read_csv("AAPL_2010_to_now.csv")
    data['Date'] = pd.to_datetime(data['Date'])
    return data

data = load_data()

# Date range selector
st.sidebar.subheader("Select Date Range")
min_date = data['Date'].min()
max_date = data['Date'].max()

start_date = st.sidebar.date_input("Start Date", 
                                 min_date,
                                 min_value=min_date,
                                 max_value=max_date)
end_date = st.sidebar.date_input("End Date", 
                                max_date,
                                min_value=min_date,
                                max_value=max_date)

# Filter data based on date range
mask = (data['Date'] >= pd.Timestamp(start_date)) & (data['Date'] <= pd.Timestamp(end_date))
filtered_data = data.loc[mask]

# Display main statistics
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Giá Hiện Tại", 
              f"${filtered_data['Close'].iloc[-1]:.2f}",
              f"{(filtered_data['Close'].iloc[-1] - filtered_data['Close'].iloc[-2]):.2f}")

with col2:
    st.metric("Giá Cao Nhất", 
              f"${filtered_data['High'].max():.2f}")

with col3:
    st.metric("Giá Thấp Nhất", 
              f"${filtered_data['Low'].min():.2f}")

with col4:
    daily_returns = filtered_data['Close'].pct_change()
    st.metric("Lợi Suất Hàng Ngày", 
              f"{daily_returns.iloc[-1]:.2%}",
              f"{daily_returns.iloc[-1]:.2%}")

if data is not None:
    # Display raw data
    st.subheader("Dữ liệu Gốc")
    st.write(data.tail())

    # Preprocess data
    WINDOW_SIZE = 60
    FEATURES = data.shape[1] - 1  # Exclude target column
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(data.iloc[:, 1:])

    # Prepare input for models
    X = []
    for i in range(WINDOW_SIZE, len(scaled_data)):
        X.append(scaled_data[i-WINDOW_SIZE:i])
    X = np.array(X)

    # Predict using both models
    predictions_5d = model_5d.predict(X)
    predictions_21d = model_21d.predict(X)

    # Predict the trend for the next day
    last_window = scaled_data[-WINDOW_SIZE:]
    last_window = np.expand_dims(last_window, axis=0)  # Add batch dimension
    next_pred_5d = model_5d.predict(last_window)[0][0]
    next_pred_21d = model_21d.predict(last_window)[0][0]

    if next_pred_5d > next_pred_21d:
        next_trend = "Tăng📈"
    else:
        next_trend = "Giảm📉"

# Display predictions in two columns
col1, col2 = st.columns(2)

# Short-term prediction (5 days)
with col1:
    st.markdown("""
        <div class="prediction-box" style="background-color: #E3F2FD; border: 2px solid #1E88E5;">
            <h2>Dự báo Ngắn hạn (5 ngày)</h2>
            <p>Dựa trên mô hình SMA 5 ngày</p>
    """, unsafe_allow_html=True)
    
    if next_pred_5d > filtered_data['Close'].iloc[-1]:
        st.markdown("""
            <div style="color: #4CAF50; font-size: 24px; font-weight: bold;">
                📈 Xu hướng Tăng
            </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
            <div style="color: #F44336; font-size: 24px; font-weight: bold;">
                📉 Xu hướng Giảm
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("</div>", unsafe_allow_html=True)

# Medium-term prediction (21 days)
with col2:
    st.markdown("""
        <div class="prediction-box" style="background-color: #FFF3E0; border: 2px solid #FF9800;">
            <h2>Dự báo Trung hạn (21 ngày)</h2>
            <p>Dựa trên mô hình SMA 21 ngày</p>
    """, unsafe_allow_html=True)
    
    if next_pred_21d > filtered_data['Close'].iloc[-1]:
        st.markdown("""
            <div style="color: #4CAF50; font-size: 24px; font-weight: bold;">
                📈 Xu hướng Tăng
            </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
            <div style="color: #F44336; font-size: 24px; font-weight: bold;">
                📉 Xu hướng Giảm
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("</div>", unsafe_allow_html=True)

# Interactive stock chart
st.subheader("Biểu đồ cổ phiếu tương tác")
fig = go.Figure()

fig.add_trace(go.Candlestick(
    x=filtered_data['Date'],
    open=filtered_data['Open'],
    high=filtered_data['High'],
    low=filtered_data['Low'],
    close=filtered_data['Close'],
    name='AAPL'
))

fig.update_layout(
    title='Lịch sử giá cổ phiếu',
    yaxis_title='Giá cổ phiếu (USD)',
    xaxis_title='Ngày',
    template='plotly_white',
    height=600
)

st.plotly_chart(fig, use_container_width=True)

# Footer
st.markdown("---")
st.markdown("""
    <div style='text-align: center'>
        <p>Nguồn dữ liệu: Yahoo Finance | Mô hình: CNN LSTM với Attention</p>
    </div>
""", unsafe_allow_html=True)

# Sidebar Footer
st.sidebar.markdown("---")
st.sidebar.info("© 2025 Công cụ dự đoán xu hướng giá cổ phiếu.")