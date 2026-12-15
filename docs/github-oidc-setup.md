# GitHub OIDC setup

Azure OIDC authentication and GHCR private image pulling are separate concerns.

## Azure OIDC

1. Create or use a Microsoft Entra application and managed user-assigned identity strategy.
2. Configure a federated credential for this GitHub repository and the `azure-production` environment or branch.
3. Limit the Azure role assignment to the deployment resource group.
4. Add these GitHub environment secrets:

```text
AZURE_CLIENT_ID
AZURE_TENANT_ID
AZURE_SUBSCRIPTION_ID
```

5. Add these GitHub environment variables:

```text
AZURE_RESOURCE_GROUP
AZURE_CONTAINER_APP
AZURE_MIGRATION_JOB
```

The workflow receives short-lived OIDC credentials and does not store Azure client secrets.

## GHCR private image pull

Container Apps deployment and GHCR authentication are separate. The workflow can push with `GITHUB_TOKEN`, but private image pull may require a separate read-capable PAT:

```text
GHCR_USERNAME
GHCR_TOKEN
```

Configure these as environment secrets. The workflow calls `az containerapp registry set`; it does not print the credential. Prefer a fine-grained/least-privilege token and rotate it.

## Environment approval

Configure a GitHub environment named `azure-production` with required reviewer approval. Restrict environment deployment branches to `codex/phase-10-azure-foundation` and the workflow is also guarded by an explicit branch check.

No deployment occurs from pull requests.
