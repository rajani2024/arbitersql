# ArbiterSQL application image.
#
# Deliberately kept RUNNING IDLE as its default command -- this is a
# dev/interactive container, not a service with its own entrypoint
# script. Exec into it to run test_graph_scenarios.py or any other
# script manually, exactly like running them locally, just inside a
# consistent, containerized environment.

FROM python:3.11-slim

# Build dependencies for packages that compile native extensions
# (cryptography, tensorflow's own dependencies). Removed after pip
# install completes, to keep the final image smaller -- this is a
# best-effort set based on common requirements for these specific
# packages; if a build error mentions a missing system library, that's
# the first place to add it.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy requirements FIRST, separately from the rest of the code -- this
# is a deliberate Docker layer-caching optimization: as long as
# requirements.txt doesn't change, Docker reuses the already-built
# dependency layer on subsequent builds instead of reinstalling
# everything from scratch every time you change a single Python file.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Now copy the actual application code.
COPY . .

# Stay running, doing nothing -- exec in manually to run scripts.
CMD ["tail", "-f", "/dev/null"]
