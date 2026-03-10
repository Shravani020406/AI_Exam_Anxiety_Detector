# AI Based Exam Anxiety Detector

This project detects exam anxiety levels using NLP and BERT.

Technologies Used
- Python
- BERT
- FastAPI
- Streamlit

Project Structure

backend/
FastAPI API

frontend/
Streamlit interface

src/
Model training and preprocessing

data/
Dataset

model/
Trained model

How to run

Install dependencies

pip install -r requirements.txt

Train model

python src/train.py

Run backend

uvicorn backend.main:app --reload

Run frontend

streamlit run frontend/app.py