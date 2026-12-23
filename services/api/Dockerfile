FROM python:3.13-slim

WORKDIR /app
COPY requirements-api.txt requirements-model-serving.txt /tmp/
RUN python -m pip install --no-cache-dir -r /tmp/requirements-api.txt

COPY services/api /app/services/api
COPY alembic.ini /app/alembic.ini
RUN addgroup --system dpapp && adduser --system --ingroup dpapp dpapp \
    && mkdir -p /var/lib/dp/audit \
    && chown -R dpapp:dpapp /app /var/lib/dp

ENV PYTHONPATH=/app/services/api
ENV DP_ENVIRONMENT=production
ENV DP_DEMO_MODE=false
ENV DP_AUDIT_DIR=/var/lib/dp/audit
ENV PYTHONDONTWRITEBYTECODE=1

EXPOSE 8000
USER dpapp
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/v1/ready')"

CMD ["python","-m","uvicorn","app.main:app","--host","0.0.0.0","--port","8000","--proxy-headers"]
