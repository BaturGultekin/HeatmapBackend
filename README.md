# ClusterChirp Backend

ClusterChirp is an integrated, scalable web platform for interactive
exploration of high-dimensional omics data with natural-language control.

This repository contains the Python/Django backend responsible for data
ingestion, preprocessing, clustering, metadata-aware analysis, correlation
analysis, functional enrichment, natural-language command processing, and
analytical session management.

**Public web server:** [https://clusterchirp.mssm.edu](https://clusterchirp.mssm.edu)

## Run ClusterChirp

The recommended way to run the complete ClusterChirp application locally
is through Docker Compose.

The frontend repository provides the Compose configuration, environment
variable template, example data files, and installation instructions:

**[ClusterChirp Installation Guide](https://github.com/GumusLab/HeatmapFrontend#quick-start-with-docker-compose)**

Both repositories provide corresponding v2.3.1 release snapshots.

- [Frontend repository](https://github.com/GumusLab/HeatmapFrontend)
- [Frontend v2.3.1 release](https://github.com/GumusLab/HeatmapFrontend/releases/tag/v2.3.1)
- [Backend v2.3.1 release](https://github.com/GumusLab/HeatmapBackend/releases/tag/v2.3.1)

## Backend Capabilities

### Structured Data Import

- CSV, TSV, TXT, and XLSX file ingestion.
- Numerical matrix and metadata boundary detection.
- Preservation of feature and sample identifiers.
- Metadata extraction along both dataset axes.
- Missing and invalid measurement diagnostics.
- Biological feature-axis resolution and confirmation.
- Structured session storage and compatibility with existing clustering workflows.

### Analytical Operations

- Data preprocessing, normalization, and missing-value imputation.
- Parallelized hierarchical clustering.
- Feature and sample filtering using metadata annotations.
- Compound metadata conditions across dataset axes.
- Search, sorting, and orientation-aware analytical operations.
- Pairwise correlation analysis for network visualization.
- Gene-set and pathway enrichment.

### Natural-Language Control

The backend supports an optional large language model interface for
translating natural-language instructions into structured, validated
analytical operations.

Supported operations include filtering, searching, sorting, clustering,
and other supported dataset and visualization manipulations.

An OpenAI API key is required for AI-assisted operations. Core graphical
analysis does not require an OpenAI API key.

The AI interface uses an external service for command interpretation.
Users should follow applicable institutional requirements when working
with sensitive data.

### Workflow and Session Management

- Session-based storage of analytical data.
- Compatibility with structured workflow replay.
- Preservation of biological identities during supported operations.
- Backend API integration with the interactive frontend.

## Architecture

| Component | Technology |
|---|---|
| Application framework | Django |
| REST API | Django REST Framework |
| Numerical processing | NumPy, pandas, SciPy |
| Clustering | SciPy, scikit-learn, Numba |
| Natural-language interface | OpenAI GPT-4o mini |
| Application server | Gunicorn |
| Container runtime | Docker |
| Full application deployment | Docker Compose |

## Backend Development

The complete application can be run without configuring a local Python
environment by following the frontend Docker Compose installation guide.

For backend development, clone this repository:

```bash
git clone https://github.com/GumusLab/HeatmapBackend.git
cd HeatmapBackend
```

Create a Python environment and install the backend dependencies.
The published backend Docker image uses Python 3.11.

```bash
python3.11 -m venv ../clusterchirp-backend-venv
source ../clusterchirp-backend-venv/bin/activate
python -m pip install -r requirements.txt
python manage.py migrate
```

Enable the structured data-import pipeline and start the development server:

```bash
export CLUSTERCHIRP_STRUCTURED_IMPORT=1
export DJANGO_ALLOWED_HOSTS=localhost,127.0.0.1
python manage.py runserver 127.0.0.1:8000
```

The backend API will be available on port 8000.

The backend does not provide the complete graphical interface independently.
Use the frontend repository to access the ClusterChirp user interface.

## API Documentation

When running the backend development server:

- Swagger: [http://localhost:8000/swagger/](http://localhost:8000/swagger/)
- ReDoc: [http://localhost:8000/redoc/](http://localhost:8000/redoc/)

Backend analytical endpoints are available under /api/heatmapdata/.

## Runtime Configuration

| Variable | Purpose |
|---|---|
| OPENAI_API_KEY | Optional API key for natural-language analytical commands |
| CLUSTERCHIRP_STRUCTURED_IMPORT | Set to 1 to enable structured data import |
| DJANGO_ALLOWED_HOSTS | Configure allowed backend hostnames |

Credentials must be supplied at runtime and must not be committed to GitHub
or embedded in Docker images.

## Docker Distribution

The backend v2.3.1 container is available through GitHub Container Registry:

```text
ghcr.io/gumuslab/clusterchirp-backend:v2.3.1
```

The matching frontend image is:

```text
ghcr.io/gumuslab/clusterchirp:v2.3.1
```

Both container images are publicly available through GitHub Container Registry
(GHCR). No registry login or personal access token is required. Use the frontend
repository's Docker Compose configuration to launch both containers together.

The default local installation does not configure persistent external
storage or production-specific infrastructure.

## Testing and Validation

The backend regression suite includes structured preprocessing, metadata
parsing, biological-axis resolution, imputation, structured filtering,
mixed-axis natural-language filtering, correlation orientation, session
storage, and API compatibility tests.

Run the structured data-import regression suite:

```bash
python manage.py test heatviz.data_import.tests
```

The v2.3.0 backend container passed all 122 tests in this suite.

Backend container publication is automated through GitHub Actions.
The image is built from a release tag and tested before publication to
GitHub Container Registry.

The complete v2.3.0 application has also been validated through local
Docker and Docker Compose smoke testing.

## Issues and Contributions

For backend-specific implementation issues, use this repository's issue
tracker.

For application-wide feedback, frontend behavior, and complete installation
questions, see the
[ClusterChirp frontend repository](https://github.com/GumusLab/HeatmapFrontend).

## Citation

If you use ClusterChirp in your research, please cite:

> Rawal, O., et al. "ClusterChirp: A GPU-accelerated Web Server for Natural Language-Guided Interactive Visualization and Analysis of Large Omics Data." arXiv preprint (2026).
> [https://doi.org/10.48550/arXiv.2602.08280](https://doi.org/10.48550/arXiv.2602.08280)

## License

The original ClusterChirp software is licensed under the
GNU Affero General Public License, version 3.0
([AGPL-3.0](LICENSE)).

Third-party software, dependencies, datasets, and other
assets remain subject to their respective licensing terms.

## Project and Availability

ClusterChirp is developed by the
[Gumus Lab](https://github.com/GumusLab) at the Icahn School of Medicine
at Mount Sinai.

The public ClusterChirp web server is freely accessible without registration.
