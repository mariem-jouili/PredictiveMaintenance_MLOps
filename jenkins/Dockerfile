FROM jenkins/jenkins:lts-jdk21

USER root

# Install system dependencies
RUN apt-get update && apt-get install -y \
    curl \
    ca-certificates \
    git \
    && rm -rf /var/lib/apt/lists/*

# Install Docker CLI
COPY --from=docker:cli /usr/local/bin/docker /usr/local/bin/docker

# Install Python 3.12 using uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

ENV UV_PYTHON_INSTALL_DIR=/opt/python

RUN uv python install 3.12

# Install Jenkins plugins
USER jenkins

COPY --chown=jenkins:jenkins plugins.txt /usr/share/jenkins/ref/plugins.txt

RUN jenkins-plugin-cli --plugin-file /usr/share/jenkins/ref/plugins.txt