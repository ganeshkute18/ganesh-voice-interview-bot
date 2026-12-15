# Azure deployment guide

This guide is manual. Repository automation does not provision Azure resources or deploy the application.

## 1. Local validation

Run:

```powershell
python -m unittest discover -s tests -v
cd frontend
npm ci
npm test
npm run build
cd ..
docker build -t northstar:test .
```

Inspect `infra/main.bicep` and `infra/dev.bicepparam`.

## 2. Azure account and subscription preparation

The user must sign in, select a subscription, verify spending limits/credits, and choose a supported region. Confirm that:

- Azure Container Apps is available in the region.
- PostgreSQL Flexible Server is available.
- Student credits are sufficient for the selected database SKU.
- The subscription permits resource-group creation and role assignments.

Do not run provisioning commands until these checks are complete.

## 3. Infrastructure review

Review:

- `infra/main.bicep`
- `infra/dev.bicepparam`
- storage public-access setting
- PostgreSQL private networking
- Container App min replicas
- Key Vault secrets

The template does not create Azure budgets or resource providers.

## 4. Manual provisioning

The user explicitly runs the deployment command after setting secure parameters:

```powershell
az group create --name northstar-dev-rg --location centralindia
az deployment group create `
  --resource-group northstar-dev-rg `
  --template-file infra/main.bicep `
  --parameters infra/dev.bicepparam `
  --parameters postgresAdminPassword='<user-generated>' flaskSecretKey='<user-generated>'
```

Use a random PostgreSQL password and Flask secret generated outside source control. Do not paste real secrets into this repository or CI logs.

## 5. GitHub OIDC configuration

Follow `docs/github-oidc-setup.md`.

## 6. Secret configuration

Configure GitHub environment variables and secrets:

- `AZURE_RESOURCE_GROUP`
- `AZURE_CONTAINER_APP`
- `AZURE_MIGRATION_JOB`
- `AZURE_CLIENT_ID`
- `AZURE_TENANT_ID`
- `AZURE_SUBSCRIPTION_ID`
- `GHCR_USERNAME`
- `GHCR_TOKEN`

Update provider keys directly in Key Vault only after confirming billing/free-tier terms. Do not add provider keys to frontend variables.

Production deployment also requires a shared Redis-compatible `RATELIMIT_STORAGE_URI`. The template does not create Redis and the app rejects `memory://` in production. Supply a Redis URI as the `ratelimitStorageUri` secure template parameter or update the Key Vault secret manually after provisioning. This is an external/manual cost decision; Azure Cache for Redis or an existing Redis service may be used.

## 7. Database migration

The deployment workflow runs the Container Apps migration job once. Do not run migrations in every application replica.

Manual fallback:

```powershell
az containerapp job start --name <migration-job-name> --resource-group <resource-group> --wait
```

## 8. First deployment

Use the manual `Deploy Azure application` workflow from `main` only after the complete Phase 6–10 PR stack has been merged in dependency order. Approve the `azure-production` environment. Verify the immutable GHCR commit-SHA tag and Container App revision.

## 9. Post-deployment verification

- Open `/health/live`.
- Open `/health/ready`.
- Register a synthetic recruiter.
- Verify private Blob upload/download.
- Verify database content isolation.
- Verify HTTPS and security headers.
- Review Container Apps logs and PostgreSQL metrics.
- Verify budgets and cost data.

Do not claim live provider, managed identity, PostgreSQL, or microphone behavior until it is tested in Azure.

## 10. Rollback and cleanup

See `docs/azure-rollback-and-cleanup.md`.
