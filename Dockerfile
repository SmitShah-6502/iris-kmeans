FROM python:3.9-slim

WORKDIR /app
COPY senti.py /app

RUN apt-get update && apt-get install -y gcc && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
RUN pip install --no-cache-dir streamlit pandas matplotlib wordcloud nrclex nltk textblob

# Download corpora for TextBlob & NLTK
RUN python -m textblob.download_corpora
RUN python -m nltk.downloader stopwords

EXPOSE 8501

CMD ["streamlit", "run", "senti.py", "--server.enableCORS=false", "--server.port=8501", "--server.address=0.0.0.0"]
