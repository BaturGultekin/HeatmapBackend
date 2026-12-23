# ClusterChirp v2.3.1 — Minerva Compatibility

## Overview

This directory provides a temporary Python 3.9-compatible dependency
configuration for deploying ClusterChirp v2.3.1 on Mount Sinai's
Minerva infrastructure.

The current Minerva Apache/mod_wsgi environment uses Python 3.9.25,
which is incompatible with the Django 5.2 dependency configuration
of the official v2.3.1 release.

This configuration preserves the complete v2.3.1 application source,
including the corrected correlation statistics, structured data
import, metadata-aware filtering, and natural-language command
validation.

## Compatibility

| Component | Version |
|---|---|
| Backend | v2.3.1 |
| Frontend | v2.3.1 |
| Python | 3.9.25 |
| Django | 4.2.30 |
| NumPy | 1.24.4 |
| Pandas | 2.0.3 |
| SciPy | 1.10.1 |
| Numba | 0.60.0 |

## Minerva Installation

Create a dedicated virtual environment using the Python installation
associated with the existing Apache/mod_wsgi module.

From the backend repository root, activate the dedicated environment
and install the compatibility dependencies.

    python -m pip install -r deployment/minerva/requirements-py39.txt
    python -m pip check

Enable structured data import in the deployment environment.

    CLUSTERCHIRP_STRUCTURED_IMPORT=1

Configure OPENAI_API_KEY securely at runtime if AI assistance is enabled.

Verify that the WSGI configuration references the correct application
directory and virtual environment.

## Regression Testing

    python manage.py test heatviz.data_import.tests --verbosity 1

## Local Docker Validation

Build the temporary backend image from a clean checkout.

    docker build --platform linux/amd64 \
      -f deployment/minerva/Dockerfile.test \
      -t clusterchirp-backend:minerva-py39-review .

Launch the application with the matching frontend image.

    docker compose -p clusterchirp-minerva-review \
      -f deployment/minerva/compose.test.yml up -d --wait

The local application is available at http://127.0.0.1:8099.

The Docker configuration in this directory is intended exclusively
for local compatibility testing.

## Validation

- All 132 backend regression tests passed.
- Python dependency consistency verified.
- Frontend and backend integration verified locally.
- Local application functionality tested with the official
  v2.3.1 frontend.

Production validation under Apache/mod_wsgi remains required.

## Security and Maintenance

Python 3.9 and Django 4.2 have reached upstream end-of-life.
This compatibility configuration is temporary and requires security
review before production use.

Validate the deployment in an isolated staging environment and
preserve the existing production environment for rollback.

Once Minerva supports the official backend runtime, this compatibility
configuration should be retired.

The official v2.3.1 release, default requirements.txt, Dockerfile,
and published container images remain unchanged.
