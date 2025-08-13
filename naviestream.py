import streamlit as st
import pandas as pd
from sklearn.naive_bayes import CategoricalNB
from sklearn.preprocessing import LabelEncoder
import numpy as np

st.title('Naive Bayes Classification (Weather & Play)')

# Upload datasets
st.subheader("Upload Training Data")
train_file = st.file_uploader("Choose train.csv", type="csv")
st.subheader("Upload Test data")
test_file = st.file_uploader("Choose test.csv", type="csv")

if train_file and test_file:
    # Load CSVs
    train = pd.read_csv(train_file)
    test = pd.read_csv(test_file)
    
    st.write("### Training Data Preview")
    st.dataframe(train)
    st.write("### Test Data Preview")
    st.dataframe(test)
    
    # Display unique values like R's levels()
    st.write(train['Weather'].value_counts())
    st.write("*Full Table*")
    st.write(train.value_counts())

    # Encode categorical columns
    le_dict = {}
    train_encoded = train.copy()
    for col in train_encoded.columns:
        le = LabelEncoder()
        train_encoded[col] = le.fit_transform(train_encoded[col])
        le_dict[col] = le

    # Train model
    X_train = train_encoded.drop('Play', axis=1)
    y_train = train_encoded['Play']
    model = CategoricalNB()
    model.fit(X_train, y_train)
    st.write("### Model Trained")
    st.write(model)

    # Encode test set using same encoders
    test_encoded = test.copy()
    for col in test_encoded.columns:
        le = le_dict[col]
        test_encoded[col] = le.transform(test_encoded[col])
    # Train model
    X_train = train_encoded.drop('Play', axis=1)
    y_train = train_encoded['Play']
    model = CategoricalNB()
    model.fit(X_train, y_train)
    st.write("### Model Trained")
    st.write(model)

    # Encode test set using same encoders
    test_encoded = test.copy()
    for col in test_encoded.columns:
        le = le_dict[col]
        test_encoded[col] = le.transform(test_encoded[col])

    # Predict
    predictions_encoded = model.predict(test_encoded)
    predictions = le_dict['Play'].inverse_transform(predictions_encoded)

    st.subheader("Predictions on Test Data")
    result_df = test.copy()
    result_df['Predicted_Play'] = predictions
    st.dataframe(result_df)