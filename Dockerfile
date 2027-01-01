# syntax=docker/dockerfile:1
# promptgauge: slim, non-root image for the CLI, the MCP server and the dashboard.
# Base pinned by digest; Python deps pinned with hashes (requirements.lock).

ARG PYTHON_IMAGE=python:3.12-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76

FROM ${PYTHON_IMAGE} AS build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /src
COPY requirements.lock ./
RUN python -m venv /opt/venv \
 && /opt/venv/bin/pip install --require-hashes -r requirements.lock
COPY pyproject.toml README.md ./
COPY promptgauge ./promptgauge
# Our own package has no hash to check; its deps are already installed from the lock.
RUN /opt/venv/bin/pip install --no-deps .

FROM ${PYTHON_IMAGE}
LABEL org.opencontainers.image.title="promptgauge" \
      org.opencontainers.image.description="Paired prompt comparisons with honest intervals"
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PG_SECRETS_DIR=/run/secrets
RUN groupadd --system --gid 10001 pg \
 && useradd --system --uid 10001 --gid pg --home-dir /data --shell /usr/sbin/nologin pg \
 && mkdir -p /data /work && chown pg:pg /data /work
COPY --from=build /opt/venv /opt/venv
COPY --chown=pg:pg examples /work/examples
USER 10001:10001
WORKDIR /work
VOLUME ["/data"]
EXPOSE 8765 8766
HEALTHCHECK NONE
ENTRYPOINT ["pgauge"]
CMD ["--help"]
