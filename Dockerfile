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
ARG INSTALL_GNN=0
RUN if [ "$INSTALL_GNN" = "1" ]; then \
      pip install --no-cache-dir . && \
      pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple 'torch==2.2.2+cpu' 'torch-geometric==2.5.3'; \
    else \
      pip install --no-cache-dir .; \
    fi
RUN python scripts/build_serving_artifacts.py
RUN if [ "$INSTALL_GNN" = "1" ]; then \
      OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 GRAPHSHIELD_GNN_THREADS=1 GRAPHSHIELD_GNN_SERVING_EPOCHS=1 PYTHONPATH=/app python scripts/build_gnn_serving_artifacts.py && \
      cp models/synthetic_graphsage_v1.pt models/synthetic-graphsage-v1.pt && \
      cp models/synthetic_graphsage_v1.json models/synthetic-graphsage-v1.json; \
    fi
EXPOSE 8000
USER 10001
CMD ["uvicorn", "backend.app:app", "--host", "0.0.0.0", "--port", "8000"]

