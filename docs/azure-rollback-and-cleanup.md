# Azure rollback and cleanup

## Rollback

1. Record the current immutable Container App revision and image tag.
2. Re-run the deployment workflow from `main` with an earlier immutable hexadecimal commit-SHA image tag.
3. Confirm `/health/live` and `/health/ready`.
4. Review database compatibility before rolling back application code.
5. Do not downgrade migrations unless a tested reversible migration exists.

If migration failed before application update, application traffic can remain on the previous revision. If migration partially completed, inspect migration status before retrying:

```powershell
az containerapp job start --name <migration-job-name> --resource-group <resource-group> --wait
```

Database data rollback is separate from code rollback and may require backup restore.

## Cleanup

Delete the resource group after reviewing Blob data and database backups:

```powershell
az group delete --name <resource-group-name> --yes --no-wait
```

This removes the Container App, migration job, PostgreSQL server, Blob storage, Key Vault, private DNS, VNet, and managed identity in the group. Verify soft-deleted Key Vault and Blob contents before accounting for deletion.

If resources were provisioned under another group or secret scope, inspect and remove them separately. Confirm budgets and GitHub environments/secrets are removed when no longer needed.
