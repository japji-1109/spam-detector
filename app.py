
import streamlit as st
import joblib
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download stopwords
nltk.download('stopwords', quiet=True)

# Load the saved model
data = joblib.load('spam_detection_model.pkl')

tfidf = data['vectorizer']
model = data['model']

# Initialise preprocessing tools
stop_words = set(stopwords.words('english'))
stop_words = stop_words - {'no', 'not', 'nor'}

stemmer = PorterStemmer()


# Text preprocessing function
def preprocess_text(text):

    # Convert to lowercase
    text = text.lower()

    # Remove special characters
    text = re.sub(r'[^a-z0-9\s]', '', text)

    # Tokenization
    tokens = text.split()

    # Remove stopwords
    tokens = [
        word for word in tokens
        if word not in stop_words
    ]

    # Stemming
    tokens = [
        stemmer.stem(word)
        for word in tokens
    ]

    # Join tokens
    return ' '.join(tokens)


# Streamlit page configuration
st.set_page_config(
    page_title="Email Spam Detector",
    page_icon="📧",
    layout="centered"
)

# Application title
st.title("📧 Email Spam Detection System")

st.write(
    "Enter an email message below to check "
    "whether it is Spam or Legitimate."
)

st.divider()

# Email input
email_text = st.text_area(
    "Enter your email message",
    placeholder="Paste your email message here...",
    height=180
)

# Prediction button
if st.button("Check Email", use_container_width=True):

    if email_text.strip() == "":
        st.warning("Please enter an email message.")

    else:

        # Preprocess input
        cleaned_text = preprocess_text(email_text)

        # Convert text into TF-IDF features
        transformed_text = tfidf.transform([cleaned_text])

        # Predict using SVM
        prediction = model.predict(transformed_text)[0]

        st.divider()

        if prediction == 1:

            st.error("This email is SPAM!")

            st.write(
                "Our machine learning model has "
                "classified this message as spam."
            )

        else:

            st.success("This email is LEGITIMATE!")

            st.write(
                "Our machine learning model has "
                "classified this message as legitimate."
            )

st.divider()

st.caption(
    "Powered by Machine Learning | "
    "TF-IDF + Support Vector Machine"
)
