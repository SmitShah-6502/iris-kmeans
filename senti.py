import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from nrclex import NRCLex
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from collections import Counter

# Download NLTK stopwords (only once)
nltk.download('stopwords')

st.title("Sentiment Analysis & WordCloud from Chat Data")

# --- File upload ---
uploaded_file = st.file_uploader("Upload a text file", type=["txt"])
if uploaded_file is not None:
    # Read text file
    texts = uploaded_file.read().decode("utf-8").splitlines()
    st.subheader("Uploaded Texts")
    st.write(texts)

    # --- Text Preprocessing ---
    ps = PorterStemmer()
    stop_words = set(stopwords.words('english'))

    def clean_text(text):
        text = re.sub(r"[/@|]", " ", text)  # Remove / @ |
        text = text.lower()  # Lowercase
        text = re.sub(r'\d+', '', text)  # Remove numbers
        text = re.sub(r'[^\w\s]', '', text)  # Remove punctuation
        text = " ".join([ps.stem(word) for word in text.split() if word not in stop_words])
        return text

    cleaned_texts = [clean_text(t) for t in texts]

    # --- Word Frequency ---
    all_words = " ".join(cleaned_texts).split()
    word_freq = Counter(all_words)
    word_freq_df = pd.DataFrame(word_freq.items(), columns=["word", "freq"]).sort_values(by="freq", ascending=False)
    st.subheader("Top Words")
    st.write(word_freq_df.head(10))

    # --- WordCloud ---
    st.subheader("WordCloud")
    wc = WordCloud(width=800, height=400, background_color="white", colormap="Dark2", random_state=1056)
    wc.generate_from_frequencies(word_freq)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    st.pyplot(fig)

    # --- Sentiment Analysis using NRC ---
    st.subheader("Sentiment Analysis")
    nrc_sentiments = NRCLex(" ".join(texts))
    sentiment_counts = pd.DataFrame(list(nrc_sentiments.raw_emotion_scores.items()), columns=["sentiment", "count"])

    # Plot sentiment counts
    fig2, ax2 = plt.subplots()
    ax2.bar(sentiment_counts["sentiment"], sentiment_counts["count"], color="skyblue")
    ax2.set_xlabel("Sentiment")
    ax2.set_ylabel("Total Count")
    ax2.set_title("Total Sentiment Score")
    plt.xticks(rotation=45)
    st.pyplot(fig2)
