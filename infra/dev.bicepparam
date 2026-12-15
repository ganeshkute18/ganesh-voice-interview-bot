using './main.bicep'

param namePrefix = 'northstar-dev'
param environmentName = 'dev'
param owner = 'student'
param location = 'centralindia'
param postgresAdminUsername = 'northstaradmin'
param databaseName = 'interviewdb'
param containerImage = 'ghcr.io/ganeshkute18/ganesh-voice-interview-bot:latest'
