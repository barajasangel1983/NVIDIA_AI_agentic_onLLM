# Use a base image with Python
FROM python:3.11-slim

# Set working directory
WORKDIR /dli

RUN apt-get update && apt-get install -y apt-utils
RUN apt-get update && apt-get install -y \
    build-essential bash curl unzip wget git libgl1 && \
    rm -rf /var/lib/apt/lists/*

#Run pip dependencies
COPY composer/requirements.txt .
RUN pip install --upgrade pip
RUN pip install -r requirements.txt
RUN pip install --upgrade \
    uv ipywidgets jupyterlab==4.5.5 jupyterlab-widgets jupyter-archive \
    jupyter-resource-usage jupytext jupyter-server-proxy \
    "jupyter-server>=2.0.0" jupyter-collaboration \
    jupyterlab-language-pack-zh-CN \
    jupyterlab-language-pack-ja-JP \
    jupyterlab-language-pack-zh-TW
WORKDIR /dli/task

# Copy a jupyterlab workspace into the image to set initial jupyter lab view. See `set-landing` for details.
COPY composer/jupyter/ /root/.jupyter

# Start JupyterLab when the container runs
ADD composer/entrypoint.sh /usr/local/bin
RUN chmod +x /usr/local/bin/*.sh
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
