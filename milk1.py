import streamlit as st
import pickle
import pandas as pd
import numpy as np
import os
import sklearn # Added this line for clarity of dependency

# --- Model Loading ---
# The model file is loaded here. We assume it's in the same directory.
MODEL_FILE = 'best_milk_quality_model.pkl'

# Check if the model file exists
if not os.path.exists(MODEL_FILE):
    st.error(f"Error: Model file '{MODEL_FILE}' not found. Please ensure it is in the same directory as this script.")
    st.stop()

# Load the trained model
try:
    # Use 'rb' for reading binary file
    with open(MODEL_FILE, 'rb') as file:
        # Note: Unpickling arbitrary files can be dangerous, but since you created the file, 
        # it is generally safe in this context.
        model = pickle.load(file) 
except Exception as e:
    # This error should now be fixed by installing scikit-learn
    st.error(f"Error loading the model: {e}")
    st.stop()

# --- Streamlit App Configuration ---
st.set_page_config(
    page_title="Milk Quality Predictor",
    layout="wide"
)

st.title("🥛 Milk Quality Prediction App")
st.markdown("Use the controls below to input the characteristics of the milk sample.")

# Feature names as expected by the model (MUST match your training data)
feature_names = ['pH', 'Temperature', 'Taste', 'Odor', 'Fat', 'Turbidity', 'Colour']

# --- Input Form ---
with st.sidebar:
    st.header("Input Features")
    
    # 1. pH (Typically 6.0 - 9.0)
    pH = st.slider('1. pH Value (Range: 6.0 to 9.0)', 
                   min_value=6.0, max_value=9.0, value=6.7, step=0.01)

    # 2. Temperature (Example range)
    temperature = st.number_input('2. Temperature (in °C)', 
                                  min_value=0.0, max_value=100.0, value=38.0, step=0.1)

    # 3-6. Binary Features (Taste, Odor, Fat, Turbidity)
    st.subheader("Sensory and Physical Attributes (Binary)")
    
    # Helper function for binary selection
    def binary_select(label):
        option = st.selectbox(label, options=['High (1)', 'Low (0)'])
        return 1 if option == 'High (1)' else 0

    taste = binary_select('3. Taste Quality')
    odor = binary_select('4. Odor Quality')
    fat = binary_select('5. Fat Content')
    turbidity = binary_select('6. Turbidity')
    
    # 7. Colour (Example range: 200 - 255)
    colour = st.number_input('7. Colour (RGB Value e.g., 240)', 
                             min_value=0, max_value=255, value=250, step=1)

# --- Prediction Logic ---
if st.button('🔬 Predict Milk Quality'):
    # Create a DataFrame for the model prediction
    # Ensure the order of features matches the model's training data
    input_data = pd.DataFrame([[pH, temperature, taste, odor, fat, turbidity, colour]], 
                              columns=feature_names)
    
    st.subheader("Prediction Result")
    
    # Make the prediction
    try:
        prediction = model.predict(input_data)
        
        # Get the probability (optional, but helpful)
        if hasattr(model, 'predict_proba'):
             prediction_proba = model.predict_proba(input_data)[0]
        else:
            prediction_proba = None
            
        # Interpret the result
        if prediction[0] == 1:
            result_text = "High Quality Milk (1)"
            result_color = "green"
            st.success(f"✅ Prediction: **{result_text}**")
        else:
            result_text = "Low Quality Milk (0)"
            result_color = "red"
            st.error(f"❌ Prediction: **{result_text}**")
            
        st.markdown("---")
        st.markdown(f"**Binary Output (0=Low, 1=High):** `{prediction[0]}`")

        if prediction_proba is not None:
             st.markdown(f"**Confidence Scores:**")
             st.info(f"Probability of Low Quality (0): **{prediction_proba[0]:.2f}**")
             st.info(f"Probability of High Quality (1): **{prediction_proba[1]:.2f}**")
             
    except Exception as e:
        st.error(f"An error occurred during prediction. Check your model and input features: {e}")

# --- Instructions ---
st.sidebar.markdown("---")
st.sidebar.markdown("""
### How to Run the App
1.  Save the code above as `streamlit_app.py`.
2.  Ensure `best_milk_quality_model.pkl` is in the same folder.
3.  Open your terminal in that folder.
4.  Run the command:
    `streamlit run streamlit_app.py`
""")