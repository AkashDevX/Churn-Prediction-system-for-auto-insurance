import streamlit as st
import numpy as np
import pandas as pd
import re
import string
import pickle
from nltk.stem import PorterStemmer

# Load the model and other necessary files
with open('../static/model/model.pickle', 'rb') as f:
    model = pickle.load(f)

with open('../static/model/corpora/stopwords/english', 'r') as file:
    sw = file.read().splitlines()

vocab = pd.read_csv('../static/model/vocabulary.txt', header=None)
tokens = vocab[0].tolist()

ps = PorterStemmer()

# Define helper functions
def remove_punctuations(text):
    for punctuation in string.punctuation:
        text = text.replace(punctuation, '')
    return text

def preprocessing(text):
    data = pd.DataFrame([text], columns=['Review Text'])
    data["Review Text"] = data["Review Text"].apply(lambda x: " ".join(x.lower() for x in x.split()))
    data["Review Text"] = data['Review Text'].apply(lambda x: " ".join(re.sub(r'^https?:\/\/.*[\r\n]*', '', x, flags=re.MULTILINE) for x in x.split()))
    data["Review Text"] = data["Review Text"].apply(remove_punctuations)
    data["Review Text"] = data['Review Text'].str.replace('\d+', '', regex=True)
    data["Review Text"] = data["Review Text"].apply(lambda x: " ".join(x for x in x.split() if x not in sw))
    data["Review Text"] = data["Review Text"].apply(lambda x: " ".join(ps.stem(x) for x in x.split()))
    return data["Review Text"].iloc[0]

def vectorizer(preprocessed_text, tokens):
    # Example vectorization logic using tokens (word list)
    vector = np.zeros(len(tokens))
    words = preprocessed_text.split()
    for word in words:
        if word in tokens:
            vector[tokens.index(word)] = 1
    return vector.reshape(1, -1)

def get_prediction(vectorized_text):
    prediction = model.predict(vectorized_text)
    if prediction == 'Yes':
        return 'Yes'
    else:
        return 'No'

# Streamlit app
st.title('Churn Prediction with Sentiment Analysis')

# File uploader for CSV input
uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

if uploaded_file:
    # Read the CSV file
    df = pd.read_csv(uploaded_file)
    
    # Check if the necessary column exists
    if 'Review Text' in df.columns:
        # Preprocess the text in each row
        df['Preprocessed Text'] = df['Review Text'].apply(preprocessing)

        # Vectorize the preprocessed text
        df['Vectorized Text'] = df['Preprocessed Text'].apply(lambda x: vectorizer(x, tokens))

        # Get predictions for each vectorized text
        df['Prediction'] = df['Vectorized Text'].apply(lambda x: get_prediction(x))

        # Display the results
        st.write(df[['Review Text', 'Prediction']])

        # Option to download results as CSV
        result_csv = df[['Review Text', 'Prediction']].to_csv(index=False)
        st.download_button(label="Download Predictions", data=result_csv, file_name='churn_predictions.csv', mime='text/csv')

    else:
        st.write("Please make sure the CSV contains a 'Review Text' column.")
