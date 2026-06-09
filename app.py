import streamlit as st
import joblib

# 1. Setup the Web Page
st.set_page_config(page_title="SMS Spam Classifier", page_icon="📱")

# 2. Load the saved model safely
@st.cache_resource
def load_model():
    try:
        return joblib.load('spam_model.pkl')
    except FileNotFoundError:
        st.error("Model file 'spam_model.pkl' not found. Please run train_model.py first.")
        return None

model = load_model()

# 3. Create the User Interface
st.title("📱 SMS Spam Classifier")
st.write("Enter a text message below to check if it's spam or normal (ham).")

# Text box for user input
user_message = st.text_area("Message:", placeholder="Type your message here...", height=150)

# 4. Handle the Prediction
if st.button("Analyze Message", type="primary"):
    if user_message.strip() == "":
        st.warning("Please enter a message to classify.")
    elif model is not None:
        # Make a prediction
        prediction = model.predict([user_message])[0]
        
        # Display the results (1 = Spam, 0 = Ham based on your train.csv)
        if prediction == 1:
            st.error("🚨 **Warning:** This message is classified as SPAM.")
        else:
            st.success("✅ **Safe:** This message appears to be normal (Ham).")