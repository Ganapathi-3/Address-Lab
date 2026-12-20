FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
RUN useradd --create-home --uid 10001 appuser

FROM base AS api
COPY requirements/api.txt /tmp/requirements.txt
RUN python -m pip install --no-cache-dir -r /tmp/requirements.txt
COPY addresslab/*.py ./addresslab/
USER appuser
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "addresslab.api:app", "--host", "0.0.0.0", "--port", "8000"]

FROM base AS dashboard
COPY requirements/dashboard.txt /tmp/requirements.txt
RUN python -m pip install --no-cache-dir -r /tmp/requirements.txt
COPY addresslab/__init__.py addresslab/batch.py ./addresslab/
COPY dashboard.py .
COPY .streamlit/config.toml ./.streamlit/
COPY ui/map.svg ui/style.css ./ui/
COPY examples/addresses.csv ./examples/
USER appuser
EXPOSE 8501
CMD ["python", "-m", "streamlit", "run", "dashboard.py", "--server.address=0.0.0.0", "--server.port=8501"]
