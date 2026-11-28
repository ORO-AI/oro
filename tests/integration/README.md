# Integration Tests

Integration tests verify that ORO services work correctly when running in Docker containers.

## Prerequisites

- Python 3.11 and [uv](https://docs.astral.sh/uv/getting-started/installation/)
- Docker and Docker Compose installed
## Quick Start

1. **Create the test environment (from the repository root):**
   ```bash
   uv venv --seed --python 3.11
   source .venv/bin/activate
   python -m pip --version
   command -v pip
   UV_PROJECT_ENVIRONMENT="$PWD/.venv" uv sync --project docker/validator/ \
     --frozen --inexact --no-install-project
   uv pip install --python .venv/bin/python pytest
   ```

   `docker/validator/pyproject.toml` declares validator dependencies, including
   `oro-sdk`; `docker/validator/uv.lock` locks the versions used by both the
   validator image and this local environment. Update these together when changing
   dependencies. The root `requirements.txt` covers host tooling dependencies and
   is not the validator or integration-test install source.
   CI checks that the SDK pin matches the lockfile and is not reintroduced in the
   root requirements. For later test runs, activate `.venv` again.

2. **Start required services:**

   The integration tests rely on `docker-compose.test.yml` for the
   `session-runtime` service required by the sandbox isolation tests:

   ```bash
   docker compose -f docker-compose.yml -f docker-compose.test.yml up -d search-server proxy session-runtime sandbox
   ```

   **Note:** Docker automatically reuses cached images if they exist, making this step fast.

3. **Run tests:**
   ```bash
   pytest tests/integration/ -v
   ```

## Troubleshooting

**Tests skip with "Container not running":**
- Start all services: `docker compose -f docker-compose.yml -f docker-compose.test.yml up -d search-server proxy session-runtime sandbox`
- Check status: `docker compose -f docker-compose.yml -f docker-compose.test.yml ps`

**Tests fail with connection errors:**
- Verify services are healthy: `docker compose -f docker-compose.yml -f docker-compose.test.yml ps`
- Check logs: `docker compose -f docker-compose.yml -f docker-compose.test.yml logs <service-name>`
- Ensure ports are not in use

**Docker Compose errors (ContainerConfig):**
- Clean up stale containers: `docker compose rm -f sandbox`
- Restart: `docker compose up -d sandbox`

## Caching and Performance Optimization

### Docker Image Caching

Docker automatically caches image layers:
- **First build**: Builds all layers
- **Subsequent builds**: Much faster (only rebuilds changed layers)
- **Image reuse**: Images built in previous Act runs persist and are automatically reused

## Testing GitHub Actions Workflow Locally

You can test the GitHub Actions workflow locally using [Act](https://github.com/nektos/act):

1. **Install Act:**
   ```bash
   # macOS
   brew install act
   
   # Linux
   curl https://raw.githubusercontent.com/nektos/act/master/install.sh | sudo bash
   ```

2. **Run workflow:**
   ```bash
   # Create secrets file
   cat > .secrets << EOF
   CHUTES_API_KEY=your-api-key
   EOF
   
   # Run workflow
   act push --secret-file .secrets
   ```

**Note:** Act has limitations with Docker Compose. For full testing, run the services manually and use pytest directly.

### Act Image Reuse

When running with Act:
- **Docker images**: Images built during Act runs persist in your local Docker daemon
- **To force rebuild**: Clear Docker cache with `docker system prune -a` (use with caution)
