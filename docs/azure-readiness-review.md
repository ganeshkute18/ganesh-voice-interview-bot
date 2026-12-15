# Phase 10.1 Azure deployment readiness review

## Dependency status

PRs #18 through #22 are open and unmerged. PR #22 is based on PR #21's Phase 9 branch, so the complete Phase 6–10 dependency chain is available on the stacked branch. The repository default branch still lacks the feature-phase changes.

## Confirmed corrections

- Deployment is now guarded to `main`, after the stack has been merged.
- Deployment image tags are restricted to hexadecimal Git commit SHAs.
- PostgreSQL public network access is explicitly disabled.
- Blob role assignment is scoped to the private container rather than the entire storage account.
- Secure Redis/Flask/AI/DB secrets are referenced through Key Vault.
- The parameter file no longer contains blank secret parameter assignments.
- Migration runs before application image update and the workflow waits for migration completion.
- Container App update waits for rollout completion.
- Workflow YAML parses locally.
- Health endpoints have deterministic tests.

## Critical remaining blockers

1. A shared Redis-compatible URI is required in production. The template does not create or validate Redis; it rejects local memory storage by application policy.
2. Bicep final compile could not be completed with the standalone executable in this environment because it returned a corrupted-bundle/arithmetic-overflow result; Azure CLI is unavailable.
3. Docker/Podman/nerdctl are unavailable, so no container image was built or inspected.
4. No Azure account, subscription, resource provider, region/SKU, managed identity, Key Vault, PostgreSQL, or Blob permission was tested.
5. GHCR private-pull credentials remain separate long-lived secret material and must be configured manually.

## Cost and exposure notes

- PostgreSQL is provisioned continuously and is the largest idle cost risk.
- Production minimum Container App replicas are set to one; development scale-to-zero remains the default.
- Key Vault, Blob, private DNS, VNet, and log/evaluation usage may continue to incur charges.
- Azure budget alerts do not enforce a hard spending cap.
- Key Vault is currently public-network reachable with RBAC; private endpoint complexity was intentionally excluded.
- Container Apps ingress is public HTTPS as required for a browser application.
- PostgreSQL public network access is disabled.
- Blob public access is disabled.

## Manual steps

1. Merge PR #18–#22 in dependency order.
2. Install Azure CLI and the Bicep CLI locally.
3. Review/compile `infra/main.bicep` and parameter values.
4. Create/select the Azure subscription and resource group.
5. Select a supported region and confirm PostgreSQL/Container Apps SKU availability.
6. Supply PostgreSQL password, Flask secret, and Redis URI through the user's secret-safe process.
7. Configure Azure OIDC and GitHub environment approval.
8. Configure private GHCR pull credentials if GHCR is private.
9. Provision resources manually.
10. Run the migration Job, deploy the application, and test health/database/storage/identity behavior.
