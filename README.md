# Workflow-CI

Repo ini menyediakan MLflow Project + GitHub Actions workflow untuk otomasi
retraining model deteksi hoax, plus Docker image untuk serving.

## Struktur
```
Workflow-CI/
├── .github/workflows/ci.yml     # CI: training otomatis + build & push Docker image
└── MLProject/
    ├── MLProject                # definisi MLflow Project
    ├── conda.yaml                # environment
    ├── modelling.py              # training + MLflow tracking + simpan joblib
    ├── serve.py                  # Flask serving sederhana (dipakai di Docker image)
    ├── Dockerfile                # build image: training saat build + serving
    ├── requirements.txt
    └── namadataset_preprocessing/hoax_preprocessing.csv
```

## Setup Secrets di GitHub (Settings → Secrets and variables → Actions)
- `DAGSHUB_USERNAME` — username DagsHub kamu
- `DAGSHUB_REPO` — nama repo DagsHub kamu
- `DAGSHUB_TOKEN` — token akses DagsHub (Settings → Tokens di DagsHub)
- `DOCKERHUB_USERNAME` — username Docker Hub kamu
- `DOCKERHUB_TOKEN` — access token Docker Hub (Account Settings → Security)

## Cara Kerja CI (`.github/workflows/ci.yml`)
1. Checkout repo
2. Install MLflow & dependencies
3. `mlflow run .` — training otomatis, tercatat ke DagsHub
4. Build Docker image (training ulang di dalam image + serving via Flask)
5. Push image ke Docker Hub: `<DOCKERHUB_USERNAME>/hoax-detection:latest`

## Menjalankan Manual (lokal, sebelum push ke GitHub)
```bash
cd MLProject
pip install -r requirements.txt
mlflow run . --env-manager=local
```

## Build & Push Docker Manual (kalau mau coba sebelum lewat CI)
```bash
cd MLProject
docker build -t <DOCKERHUB_USERNAME>/hoax-detection:latest .
docker login
docker push <DOCKERHUB_USERNAME>/hoax-detection:latest
```

Setelah image berhasil di-push, tautan Docker Hub-nya:
`https://hub.docker.com/r/<DOCKERHUB_USERNAME>/hoax-detection`
— masukkan tautan ini ke README repo ini sesuai instruksi submission
("Tautan ke Docker Hub").

## Menjalankan Container Hasil Build
```bash
docker run -p 5000:5000 <DOCKERHUB_USERNAME>/hoax-detection:latest
curl -X POST http://localhost:5000/predict -H "Content-Type: application/json" \
  -d '{"text": "Bawang putih dicampur madu sembuhkan segala penyakit"}'
```
