import pandas as pd
import numpy as np
import joblib
import streamlit as st
# Load pre-trained tuned model
loaded_model = joblib.load('california_housing_model_tuned.pkl')
st.title("California Housing Price Prediction (Fast UI)")
st.sidebar.header("Input Parameters")
def user_input_features():
   MedInc = st.sidebar.slider('Median Income (10k USD)', 0.5, 15.0, 3.0)
   HouseAge = st.sidebar.slider('House Age', 1, 52, 20)
   AveRooms = st.sidebar.slider('Average Rooms', 1.0, 10.0, 5.0)
   AveBedrms = st.sidebar.slider('Average Bedrooms', 0.5, 5.0, 1.0)
   Population = st.sidebar.slider('Population', 1, 4000, 1000)
   AveOccup = st.sidebar.slider('Average Occupancy', 1.0, 5.0, 3.0)
   Latitude = st.sidebar.slider('Latitude', 32.0, 42.0, 37.0)
   Longitude = st.sidebar.slider('Longitude', -124.0, -113.0, -118.0)
   rooms_per_household = AveRooms / AveOccup
   bedrooms_per_room = AveBedrms / AveRooms
   population_per_household = Population / AveOccup
   data_input = {
       'MedInc': MedInc,
       'HouseAge': HouseAge,
       'AveRooms': AveRooms,
       'AveBedrms': AveBedrms,
       'Population': Population,
       'AveOccup': AveOccup,
       'Latitude': Latitude,
       'Longitude': Longitude,
       'rooms_per_household': rooms_per_household,
       'bedrooms_per_room': bedrooms_per_room,
       'population_per_household': population_per_household
   }
   return pd.DataFrame(data_input, index=[0])
input_df = user_input_features()
# Prediction
prediction = loaded_model.predict(input_df)
st.subheader('Predicted Median House Value')
st.write(f"${prediction[0] * 100000:.2f}")