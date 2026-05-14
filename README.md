# Multi-Task NLP System

## Overview
This project is an end-to-end multi-task Natural Language Processing (NLP) system capable of performing three distinct processing tasks:
1. **Sentiment Analysis** (Positive/Negative classification) 
2. **Named Entity Recognition (NER)** (Token classification across 9 entities)
3. **Question Answering (QA)** (Extractive span identification)

Instead of relying on uniquely fine-tuned models for each task, this application integrates a unified **BERT/DistilBERT** foundation model sharing its encoder weights across three customized classification heads.

The infrastructure utilizes:
* **MLflow** for robust experiment tracking and artifact storing.
* **ONNX** runtime to export optimized model states ensuring high-performance local inference. 
* **FastAPI** to securely host the unified model through typed validation endpoints.
* **Prometheus** for telemetry recording the frequency and latencies traversing the active application.
* **Docker Compose** orchestrating the components flawlessly.

---

## Architecture & Implementation Challenges

### The Multi-Task Paradigm
Using a shared-encoder, multi-head approach speeds up the memory bandwidth bottlenecks dramatically. We structured the `MultiTaskModel` (detailed inside `src/train.py`) to split logits respectively across:
- **Sentiment Head**: Utilizes pooled output states indexing binary bounds.
- **NER Head**: Projects directly off hidden states sequentially across the 9 ConLL2003 formats. 
- **QA Head**: Employs two logit outputs determining explicit `start` and `end` indices across the text sequence.

### Challenges Encountered
Exporting conditional dynamic inputs securely into ONNX required wrapping the model into an `ExportWrapper`. ONNX handles statically traced graphs smoothly, thus ensuring `batch_size` and `sequence_length` axes were explicitly marked `dynamic_axes` fixed the constraint handling varied batch lengths downstream inference. Training times for transformer networks are steep so our internal configurations rely on `distilbert-base-uncased` ensuring optimal deployment footprints. 

---

## Setup & Deployment Instructions

### 1. Pre-Requisites
- Ensure **Docker** and **Docker Compose** are installed upon your system.

### 2. Environment Configuration
Create a local `.env` copy targeting your deployment configurations mimicking the mock setup.
```bash
cp .env.example .env
```
Inside `.env`, verify:
```env
MLFLOW_TRACKING_URI=http://mlflow:5000
MLFLOW_EXPERIMENT_NAME=MultiTaskNLP
```

### 3. Spin Up Application 
Execute the orchestration command which automatically builds the image, processes the raw huggingface datasets generating correct artifacts into `/data/processed/`, trains and caches the ONNX payloads, and then deploys the FastAPI infrastructure seamlessly.
```bash
docker-compose up --build -d
```
All system containers possess dedicated docker `healthcheck` ensuring endpoints don't accept traffic till initialized.

---

## API Usage Examples

The API acts automatically validating incoming payload via Pydantic mapping `HTTP 422 Unprocessable Entity` heavily when invalid properties strike. Below is the valid format implementations. 

### Sentiment Analysis
```bash
curl -X 'POST' \
  'http://localhost:8000/predict/sentiment' \
  -H 'Content-Type: application/json' \
  -d '{
  "text": "This application resolves major bottlenecks!"
}'
```

### Named Entity Recognition (NER)
```bash
curl -X 'POST' \
  'http://localhost:8000/predict/ner' \
  -H 'Content-Type: application/json' \
  -d '{
  "text": "Apple is looking at buying a startup in the U.K. for $1 billion."
}'
```

### Question Answering (QA)
```bash
curl -X 'POST' \
  'http://localhost:8000/predict/qa' \
  -H 'Content-Type: application/json' \
  -d '{
  "context": "Docker helps orchestrate large engineering applications safely across isolated boundaries unifying local states.",
  "question": "What does Docker help with?"
}'
```

### Operations Observation
Metrics mapping and readiness states are visible without JSON mappings at:
* **Prometheus Metrics**: `GET http://localhost:8000/metrics`
* **Service Readiness**: `GET http://localhost:8000/health`
* **MLflow Tracking Dashboard**: `http://localhost:5000`
