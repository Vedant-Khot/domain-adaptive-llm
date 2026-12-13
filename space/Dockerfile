FROM python:3.11-slim
RUN useradd -m -u 1000 user
WORKDIR /home/user/app
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir flask markdown tiktoken huggingface_hub
COPY --chown=user . .
USER user
ENV HOST=0.0.0.0 PORT=7860
EXPOSE 7860
# v5 checkpoint + abstracts are uploaded into the private Space repo itself (Git LFS)
CMD ["python", "web/app.py"]
