# Serves the Gradio demo. Build:  docker build -t cardiac-mri .
# Run:  docker run -p 7860:7860 -v $PWD/runs:/app/runs cardiac-mri
FROM python:3.11-slim

WORKDIR /app
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir -e ".[app]"
COPY app ./app

ENV GRADIO_SERVER_NAME=0.0.0.0
EXPOSE 7860
CMD ["python", "app/app.py", "--checkpoint", "runs/model/best.pt", "--classifier", "runs/model/diagnosis.joblib"]
