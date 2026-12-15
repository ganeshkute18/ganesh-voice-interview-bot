targetScope = 'resourceGroup'

@description('Azure region for all resources.')
param location string = 'centralindia'

@description('Unique short deployment name.')
@minLength(3)
@maxLength(20)
param namePrefix string

@description('Development or production environment label.')
@allowed([
  'dev'
  'prod'
])
param environmentName string = 'dev'

@description('Owner or cost-center tag.')
param owner string = 'student-project'

@secure()
@description('PostgreSQL administrator password. Do not commit this value.')
param postgresAdminPassword string

@description('PostgreSQL administrator username.')
param postgresAdminUsername string = 'northstaradmin'

@description('PostgreSQL database name.')
param databaseName string = 'interviewdb'

@description('Container image, such as ghcr.io/owner/ganesh-voice-interview-bot:tag.')
param containerImage string

@secure()
@description('Optional Gemini API key. Leave empty to keep AI disabled.')
param geminiApiKey string = ''

@secure()
@description('Optional Groq API key. Leave empty to keep speech/AI disabled.')
param groqApiKey string = ''

@secure()
@description('Flask SECRET_KEY. Supply a strong random value during manual provisioning.')
param flaskSecretKey string

@secure()
@description('Shared Redis URI for production Flask-Limiter. Leave empty only if provisioning will also configure a compatible Redis endpoint.')
param ratelimitStorageUri string = ''

var tags = {
  project: 'ganesh-voice-interview-bot'
  environment: environmentName
  owner: owner
  managedBy: 'github-actions-bicep'
}

var storageAccountName = '${toLower(replace(namePrefix, '-', ''))}${uniqueString(resourceGroup().id, namePrefix)}'
var keyVaultName = 'kv${take(toLower(replace(namePrefix, '-', '')), 8)}${take(uniqueString(resourceGroup().id, namePrefix), 8)}'
var managedEnvironmentName = 'acae-${namePrefix}'
var containerAppName = 'aca-${namePrefix}'
var migrationJobName = 'job-${namePrefix}-migration'

resource virtualNetwork 'Microsoft.Network/virtualNetworks@2023-11-01' = {
  name: 'vnet-${namePrefix}'
  location: location
  tags: tags
  properties: {
    addressSpace: {
      addressPrefixes: [
        '10.20.0.0/16'
      ]
    }
    subnets: [
      {
        name: 'snet-container-apps'
        properties: {
          addressPrefix: '10.20.0.0/23'
          delegations: [
            {
              name: 'aca-delegation'
              properties: {
                serviceName: 'Microsoft.App/environments'
              }
            }
          ]
        }
      }
      {
        name: 'snet-postgresql'
        properties: {
          addressPrefix: '10.20.2.0/24'
          delegations: [
            {
              name: 'postgresql-delegation'
              properties: {
                serviceName: 'Microsoft.DBforPostgreSQL/flexibleServers'
              }
            }
          ]
        }
      }
    ]
  }
}

resource privateDnsZone 'Microsoft.Network/privateDnsZones@2020-06-01' = {
  name: 'privatelink.postgres.database.azure.com'
  location: 'global'
  tags: tags
}

resource privateDnsLink 'Microsoft.Network/privateDnsZones/virtualNetworkLinks@2020-06-01' = {
  parent: privateDnsZone
  name: 'postgres-vnet-link'
  location: 'global'
  tags: tags
  properties: {
    virtualNetwork: {
      id: virtualNetwork.id
    }
    registrationEnabled: false
  }
}

resource postgres 'Microsoft.DBforPostgreSQL/flexibleServers@2023-12-01-preview' = {
  name: 'pg-${namePrefix}-${uniqueString(resourceGroup().id, namePrefix)}'
  location: location
  tags: tags
  sku: {
    name: 'Standard_B1ms'
    tier: 'Burstable'
  }
  properties: {
    administratorLogin: postgresAdminUsername
    administratorLoginPassword: postgresAdminPassword
    version: '16'
    storage: {
      storageSizeGB: 32
      autoGrow: 'Disabled'
    }
    network: {
      delegatedSubnetResourceId: virtualNetwork.properties.subnets[1].id
      privateDnsZoneArmResourceId: privateDnsZone.id
      publicNetworkAccess: 'Disabled'
    }
    backup: {
      backupRetentionDays: 7
      geoRedundantBackup: 'Disabled'
    }
    highAvailability: {
      mode: 'Disabled'
    }
  }
  dependsOn: [
    privateDnsLink
  ]
}

resource postgresDatabase 'Microsoft.DBforPostgreSQL/flexibleServers/databases@2023-12-01-preview' = {
  parent: postgres
  name: databaseName
  properties: {
    charset: 'UTF8'
    collation: 'en_US.utf8'
  }
}

resource storageAccount 'Microsoft.Storage/storageAccounts@2023-05-01' = {
  name: substring(storageAccountName, 0, min(length(storageAccountName), 24))
  location: location
  tags: tags
  sku: {
    name: 'Standard_LRS'
  }
  kind: 'StorageV2'
  properties: {
    allowBlobPublicAccess: false
    minimumTlsVersion: 'TLS1_2'
    supportsHttpsTrafficOnly: true
  }
}

resource blobService 'Microsoft.Storage/storageAccounts/blobServices@2023-05-01' = {
  parent: storageAccount
  name: 'default'
  properties: {
    deleteRetentionPolicy: {
      enabled: true
      days: 7
    }
  }
}

resource privateContainer 'Microsoft.Storage/storageAccounts/blobServices/containers@2023-05-01' = {
  parent: blobService
  name: 'private-interview-files'
  properties: {
    publicAccess: 'None'
  }
}

resource keyVault 'Microsoft.KeyVault/vaults@2023-07-01' = {
  name: keyVaultName
  location: location
  tags: tags
  properties: {
    tenantId: subscription().tenantId
    enableRbacAuthorization: true
    enableSoftDelete: true
    softDeleteRetentionInDays: 7
    publicNetworkAccess: 'Enabled'
    sku: {
      family: 'A'
      name: 'standard'
    }
  }
}

resource managedIdentity 'Microsoft.ManagedIdentity/userAssignedIdentities@2023-01-31' = {
  name: 'id-${namePrefix}'
  location: location
  tags: tags
}

var databaseUrl = 'postgresql+psycopg://${postgresAdminUsername}:${uriComponent(postgresAdminPassword)}@${postgres.properties.fullyQualifiedDomainName}:5432/${databaseName}?sslmode=require'

resource secretDatabaseUrl 'Microsoft.KeyVault/vaults/secrets@2023-07-01' = {
  parent: keyVault
  name: 'database-url'
  properties: {
    value: databaseUrl
  }
}

resource secretGemini 'Microsoft.KeyVault/vaults/secrets@2023-07-01' = {
  parent: keyVault
  name: 'gemini-api-key'
  properties: {
    value: geminiApiKey
  }
}

resource secretGroq 'Microsoft.KeyVault/vaults/secrets@2023-07-01' = {
  parent: keyVault
  name: 'groq-api-key'
  properties: {
    value: groqApiKey
  }
}

resource secretFlask 'Microsoft.KeyVault/vaults/secrets@2023-07-01' = {
  parent: keyVault
  name: 'flask-secret-key'
  properties: {
    value: flaskSecretKey
  }

  resource secretRatelimit 'Microsoft.KeyVault/vaults/secrets@2023-07-01' = {
    parent: keyVault
    name: 'ratelimit-storage-uri'
    properties: {
      value: ratelimitStorageUri
    }
  }
}

resource blobRoleAssignment 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(privateContainer.id, managedIdentity.id, 'ba92f5b4-2d11-453d-a403-e96b0029c9fe')
  scope: privateContainer
  properties: {
    principalId: managedIdentity.properties.principalId
    principalType: 'ServicePrincipal'
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', 'ba92f5b4-2d11-453d-a403-e96b0029c9fe')
  }
}

resource kvSecretRoleAssignment 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(keyVault.id, managedIdentity.id, '4633458b-17de-408a-b874-0445c86b69e6')
  scope: keyVault
  properties: {
    principalId: managedIdentity.properties.principalId
    principalType: 'ServicePrincipal'
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', '4633458b-17de-408a-b874-0445c86b69e6')
  }
}

resource containerAppsEnvironment 'Microsoft.App/managedEnvironments@2024-03-01' = {
  name: managedEnvironmentName
  location: location
  tags: tags
  properties: {
    zoneRedundant: false
    vnetConfiguration: {
      infrastructureSubnetId: virtualNetwork.properties.subnets[0].id
      internal: false
    }
  }
}

resource containerApp 'Microsoft.App/containerApps@2024-03-01' = {
  name: containerAppName
  location: location
  tags: tags
  identity: {
    type: 'UserAssigned'
    userAssignedIdentities: {
      '${managedIdentity.id}': {}
    }
  }
  properties: {
    managedEnvironmentId: containerAppsEnvironment.id
    configuration: {
      activeRevisionsMode: 'Single'
      ingress: {
        external: true
        targetPort: 8080
        transport: 'auto'
        allowInsecure: false
      }
      secrets: [
        {
          name: 'database-url'
          keyVaultUrl: '${keyVault.properties.vaultUri}secrets/database-url'
          identity: managedIdentity.id
        }
        {
          name: 'ratelimit-storage-uri'
          keyVaultUrl: '${keyVault.properties.vaultUri}secrets/ratelimit-storage-uri'
          identity: managedIdentity.id
        }
        {
          name: 'flask-secret-key'
          keyVaultUrl: '${keyVault.properties.vaultUri}secrets/flask-secret-key'
          identity: managedIdentity.id
        }
        {
          name: 'gemini-api-key'
          keyVaultUrl: '${keyVault.properties.vaultUri}secrets/gemini-api-key'
          identity: managedIdentity.id
        }
        {
          name: 'groq-api-key'
          keyVaultUrl: '${keyVault.properties.vaultUri}secrets/groq-api-key'
          identity: managedIdentity.id
        }
        {
          name: 'ratelimit-storage-uri'
          keyVaultUrl: '${keyVault.properties.vaultUri}secrets/ratelimit-storage-uri'
          identity: managedIdentity.id
        }
      ]
    }
    template: {
      containers: [
        {
          name: 'web'
          image: containerImage
          resources: {
            cpu: json('0.25')
            memory: '0.5Gi'
          }
          env: [
            { name: 'APP_ENV', value: 'production' }
            { name: 'DATABASE_URL', secretRef: 'database-url' }
            { name: 'RATELIMIT_STORAGE_URI', secretRef: 'ratelimit-storage-uri' }
            { name: 'SECRET_KEY', secretRef: 'flask-secret-key' }
            { name: 'GEMINI_API_KEY', secretRef: 'gemini-api-key' }
            { name: 'GROQ_API_KEY', secretRef: 'groq-api-key' }
            { name: 'RATELIMIT_STORAGE_URI', secretRef: 'ratelimit-storage-uri' }
            { name: 'STORAGE_BACKEND', value: 'azure' }
            { name: 'AZURE_STORAGE_ACCOUNT_URL', value: 'https://${storageAccount.name}.blob.${environment().suffixes.storage}' }
            { name: 'AZURE_STORAGE_CONTAINER', value: privateContainer.name }
            { name: 'PRIVATE_UPLOAD_DIR', value: '/tmp/northstar-private' }
            { name: 'LLM_PROVIDER', value: 'gemini' }
            { name: 'LLM_GEMINI_BILLING_TIER', value: 'unknown' }
            { name: 'LLM_GROQ_BILLING_TIER', value: 'unknown' }
            { name: 'LLM_GROQ_FALLBACK_ENABLED', value: 'false' }
            { name: 'SPEECH_PROVIDER_BILLING_TIER', value: 'unknown' }
          ]
          probes: [
            {
              type: 'Liveness'
              httpGet: {
                path: '/health/live'
                port: 8080
              }
              periodSeconds: 30
              timeoutSeconds: 5
              failureThreshold: 3
            }
            {
              type: 'Readiness'
              httpGet: {
                path: '/health/ready'
                port: 8080
              }
              periodSeconds: 30
              timeoutSeconds: 5
              failureThreshold: 3
            }
          ]
        }
      ]
      scale: {
        minReplicas: environmentName == 'prod' ? 1 : 0
        maxReplicas: 2
        rules: [
          {
            name: 'http-scaling'
            http: {
              metadata: {
                concurrentRequests: '20'
              }
            }
          }
        ]
      }
    }
  }
  dependsOn: [
    blobRoleAssignment
    kvSecretRoleAssignment
  ]
}

resource migrationJob 'Microsoft.App/jobs@2024-03-01' = {
  name: migrationJobName
  location: location
  tags: tags
  identity: {
    type: 'UserAssigned'
    userAssignedIdentities: {
      '${managedIdentity.id}': {}
    }
  }
  properties: {
    environmentId: containerAppsEnvironment.id
    configuration: {
      triggerType: 'Manual'
      replicaTimeout: 600
      replicaRetryLimit: 1
      secrets: [
        {
          name: 'database-url'
          keyVaultUrl: '${keyVault.properties.vaultUri}secrets/database-url'
          identity: managedIdentity.id
        }
      ]
    }
    template: {
      containers: [
        {
          name: 'migration'
          image: containerImage
          command: [
            'python'
            '-m'
            'flask'
            '--app'
            'app'
            'db'
            'upgrade'
          ]
          resources: {
            cpu: json('0.25')
            memory: '0.5Gi'
          }
          env: [
            { name: 'APP_ENV', value: 'production' }
            { name: 'DATABASE_URL', secretRef: 'database-url' }
            { name: 'STORAGE_BACKEND', value: 'azure' }
            { name: 'AZURE_STORAGE_ACCOUNT_URL', value: 'https://${storageAccount.name}.blob.${environment().suffixes.storage}' }
            { name: 'AZURE_STORAGE_CONTAINER', value: privateContainer.name }
          ]
        }
      ]
    }
  }
}

output containerAppName string = containerApp.name
output containerAppFqdn string = containerApp.properties.configuration.ingress.fqdn
output migrationJobName string = migrationJob.name
output storageAccountName string = storageAccount.name
output storageContainerName string = privateContainer.name
output keyVaultName string = keyVault.name
output postgresServerName string = postgres.name
