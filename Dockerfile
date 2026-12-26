FROM python:3.11-slim
RUN useradd -m -u 1000 user
WORKDIR /app
ENV HF_HOME=/app/.cache/huggingface PORT=7860 BIZQUERY_GENERATOR=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY --chown=user . .
RUN chown user /app && mkdir -p data/index && chown -R user data
USER user
# Bake models and the sample index into the image so the first visit is fast.
RUN python scripts/warmup.py
EXPOSE 7860
CMD ["sh", "-c", "streamlit run app.py --server.port=$PORT --server.address=0.0.0.0"]
