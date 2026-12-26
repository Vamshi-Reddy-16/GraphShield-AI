FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY backend backend
COPY graph graph
COPY ml ml
COPY sdk sdk
COPY scripts scripts
COPY data data
COPY reports reports
RUN pip install --no-cache-dir .
RUN python scripts/build_serving_artifacts.py
EXPOSE 8000
USER 10001
CMD ["uvicorn", "backend.app:app", "--host", "0.0.0.0", "--port", "8000"]

