# Azure cost estimate

No Azure resources or purchases are made by this repository. The estimates below are planning ranges, not quotes.

| Resource | Development assumption | Main cost driver |
| --- | --- | --- |
| Azure Container Apps | Consumption environment, 0 minimum replicas | vCPU/memory seconds and public ingress |
| PostgreSQL Flexible Server | Burstable `Standard_B1ms`, 32 GB | Provisioned compute/storage even if idle |
| Blob Storage | Standard LRS, private container | Stored GB, operations, egress |
| Key Vault | Standard, few secrets | Secret operations and data transactions |
| Virtual Network/private DNS | 1 VNet and private DNS zone | Usually low/zero, but review region/network charges |
| Container registry | GHCR instead of Azure Container Registry | GHCR plan/storage and egress |
| Redis rate-limit store | Not provisioned by this template | Additional cost if Azure Managed Redis/Azure Cache for Redis is chosen |

PostgreSQL is the most likely continuing cost because it remains allocated even when the application has no traffic. Container Apps scale-to-zero helps development costs.

## Spending safeguards

- Keep development replicas at zero.
- Use PostgreSQL burstable/non-high-availability configuration only while appropriate.
- Disable geo-redundant backup and use the smallest documented storage size.
- Set budgets and alerts in Azure Cost Management.
- Azure budget alerts notify but do not enforce a hard spending cap.
- Deallocate/delete the resource group when the environment is no longer needed.
- Do not enable paid AI fallback or paid speech tier without operator confirmation.
- Do not add Application Insights unless daily ingestion and retention limits are reviewed.

For exact monthly costs, open the Azure Pricing Calculator and enter the selected region, SKU, storage, backup, and traffic assumptions.
