# Serveur QUANT-FR : vLLM (API compatible OpenAI) + réglages des modèles QUANT-FR.
# Le modèle n'est pas dans l'image : il est monté dans /models (voir docs/deploiement.md).
FROM vllm/vllm-openai:v0.34.0

COPY pyproject.toml readme.md /opt/quant-fr/
COPY src /opt/quant-fr/src
RUN pip install --no-cache-dir --no-deps /opt/quant-fr

ENV QUANT_FR_MODEL_DIR=/models \
    QUANT_FR_PORT=8000
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=600s --retries=3 \
  CMD python3 -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/health' % os.environ['QUANT_FR_PORT'], timeout=4)"
ENTRYPOINT ["python3", "-m", "quant_fr.serve"]
