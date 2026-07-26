FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY modelling.py .
COPY serve.py .
COPY namadataset_preprocessing/ namadataset_preprocessing/

# Latih model saat build image, hasilnya ikut ter-bake ke dalam image
RUN python modelling.py --data_path namadataset_preprocessing/hoax_preprocessing.csv

EXPOSE 5000
CMD ["python", "serve.py"]
