# Azure architecture

This phase prepares but does not provision Azure infrastructure. The proposed architecture is intentionally minimal:

```text
GitHub Actions OIDC
        |
        v
Azure Container Apps --> Azure PostgreSQL Flexible Server (private)
        |
        +--> Azure Blob Storage (private)
        +--> Azure Key Vault
        +--> Gemini/Groq APIs (server-side, only if explicitly enabled)
```

## Resources

- **Container Apps managed environment:** hosts the single Flask/React container. Development scale can reach zero; production can use a minimum replica if cold starts are unacceptable.
- **Container App:** public HTTPS ingress on port 8080, liveness/readiness probes, HTTP scaling, non-root container.
- **Migration job:** manually triggered Container Apps Job executes `flask db upgrade` once per release.
- **PostgreSQL Flexible Server:** private, TLS-required database using a delegated subnet and private DNS. A burstable development SKU is selected.
- **Private Blob container:** stores resumes and private generated audio assets. Public blob access is disabled.
- **Key Vault:** stores PostgreSQL URL, Flask secret, and optional provider keys.
- **User-assigned managed identity:** grants private Blob data access and Key Vault secret access.
- **Virtual Network:** isolates Container Apps and PostgreSQL subnets. This avoids public PostgreSQL ingress.
- **Redis-compatible rate-limit store:** not provisioned by this template. Production requires an external/shared Redis URI because local memory storage is rejected in production.
- **GitHub Actions:** builds and tests PR code, OIDC-deploys infrastructure/applications, and pushes immutable GHCR images.

## Cost drivers

- Container Apps compute consumption and PostgreSQL compute/storage.
- Blob storage capacity, operations, egress, and soft-delete.
- Key Vault operations and managed HSM only if added later.
- Private PostgreSQL and networking remain chargeable while provisioned.
- GitHub-hosted Actions and GHCR pricing still depend on repository/account limits.
- Azure credits and regional availability may differ; verify the current Azure Pricing Calculator before provisioning.

Application Insights is intentionally omitted by default to avoid unexpected ingestion charges. Azure Monitor remains available as an optional later phase.
