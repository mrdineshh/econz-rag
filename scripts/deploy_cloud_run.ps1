# scripts/deploy_cloud_run.ps1
# Automated Google Cloud Run Deployment with Cloud SQL, GCS & Secret Manager

param (
    [string]$ProjectId = "testing-vaishnavi",
    [string]$Region = "asia-south1",
    [string]$ServiceName = "econz-rag-assistant",
    # Deploy the new revision WITHOUT sending it traffic, reachable at a tagged URL for a smoke test.
    # Re-run without the switch (or run `gcloud run services update-traffic --to-latest`) to go live.
    [switch]$NoTraffic,
    # The vector store (data/qdrant_db) is embedded in the image and holds a single-process lock, so
    # more than one instance cannot share it. Raise this only after moving to a hosted Qdrant.
    [int]$MaxInstances = 1
)

Write-Host "========================================================" -ForegroundColor Cyan
Write-Host "  Deploying Econz RAG Assistant to Google Cloud Run" -ForegroundColor Cyan
Write-Host "  Project ID : $ProjectId" -ForegroundColor Cyan
Write-Host "  Region     : $Region" -ForegroundColor Cyan
Write-Host "  Service    : $ServiceName" -ForegroundColor Cyan
Write-Host "========================================================" -ForegroundColor Cyan

# 1. Set Active GCP Project
Write-Host "[1/6] Setting active GCP project..." -ForegroundColor Yellow
gcloud config set project $ProjectId

# 2. Enable Required GCP APIs
Write-Host "[2/6] Enabling required Google Cloud APIs..." -ForegroundColor Yellow
gcloud services enable `
    run.googleapis.com `
    secretmanager.googleapis.com `
    artifactregistry.googleapis.com `
    cloudbuild.googleapis.com `
    sqladmin.googleapis.com `
    storage.googleapis.com

# 3. Read .env and Sync Secrets into Google Secret Manager
Write-Host "[3/6] Syncing Secrets into Google Secret Manager..." -ForegroundColor Yellow

$EnvContent = @{}
if (Test-Path ".env") {
    Get-Content ".env" | ForEach-Object {
        if ($_ -match "^\s*([^#=]+)\s*=\s*(.*)$") {
            $EnvContent[$matches[1].Trim()] = $matches[2].Trim()
        }
    }
}

function Sync-Secret {
    param ([string]$SecretName, [string]$SecretValue)
    if ($SecretValue) {
        $cleanVal = $SecretValue.Trim()
        gcloud secrets describe $SecretName --project=$ProjectId 2>$null
        if ($LASTEXITCODE -ne 0) {
            Write-Host "  Creating secret: $SecretName..." -ForegroundColor Green
            gcloud secrets create $SecretName --replication-policy="automatic" --project=$ProjectId
        } else {
            # Already stored with the same value: do not pile up identical versions.
            $current = ((gcloud secrets versions access latest --secret=$SecretName --project=$ProjectId 2>$null) -join "").Trim()
            if ($current -eq $cleanVal) {
                Write-Host "  $SecretName unchanged in Secret Manager." -ForegroundColor DarkGray
                return
            }
        }
        $tmp = [System.IO.Path]::GetTempFileName()
        $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
        [System.IO.File]::WriteAllText($tmp, $cleanVal, $utf8NoBom)
        gcloud secrets versions add $SecretName --data-file=$tmp --project=$ProjectId --quiet
        Remove-Item $tmp -Force
    }
}

Sync-Secret -SecretName "GEMINI_API_KEY" -SecretValue $EnvContent["GEMINI_API_KEY"]
Sync-Secret -SecretName "DB_PASS" -SecretValue $EnvContent["DB_PASS"]
Sync-Secret -SecretName "DATABASE_URL" -SecretValue $EnvContent["DATABASE_URL"]
Sync-Secret -SecretName "GOOGLE_CLIENT_ID" -SecretValue $EnvContent["GOOGLE_CLIENT_ID"]
Sync-Secret -SecretName "GOOGLE_CLIENT_SECRET" -SecretValue $EnvContent["GOOGLE_CLIENT_SECRET"]
# Required by the application (see .env.example). Synced only if present in .env; otherwise they
# must already exist in Secret Manager - the checks in step 5 stop the deploy if they do not.
Sync-Secret -SecretName "DRIVE_TOKEN_ENCRYPTION_KEY" -SecretValue $EnvContent["DRIVE_TOKEN_ENCRYPTION_KEY"]
Sync-Secret -SecretName "LINK_SIGNING_SECRET" -SecretValue $EnvContent["LINK_SIGNING_SECRET"]

# 4. Grant Cloud Run Service Account permissions (Cloud SQL, GCS, Secret Manager)
Write-Host "[4/6] Granting IAM roles to Cloud Run Service Account..." -ForegroundColor Yellow
$ProjectNumber = (gcloud projects describe $ProjectId --format="value(projectNumber)")
$ComputeSA = "$ProjectNumber-compute@developer.gserviceaccount.com"

gcloud projects add-iam-policy-binding $ProjectId `
    --member="serviceAccount:$ComputeSA" `
    --role="roles/secretmanager.secretAccessor"

gcloud projects add-iam-policy-binding $ProjectId `
    --member="serviceAccount:$ComputeSA" `
    --role="roles/cloudsql.client"

gcloud projects add-iam-policy-binding $ProjectId `
    --member="serviceAccount:$ComputeSA" `
    --role="roles/storage.objectAdmin"

# 5. Build and Deploy to Cloud Run
Write-Host "[5/6] Building container and deploying to Cloud Run..." -ForegroundColor Yellow
$CloudSqlInstance = if ($EnvContent["CLOUD_SQL_CONNECTION_NAME"]) { $EnvContent["CLOUD_SQL_CONNECTION_NAME"] } else { "${ProjectId}:${Region}:rag-db" }
$DbUser = if ($EnvContent["DB_USER"]) { $EnvContent["DB_USER"] } else { "postgres" }
$DbName = if ($EnvContent["DB_NAME"]) { $EnvContent["DB_NAME"] } else { "postgres" }
$GcsBucket = if ($EnvContent["GCS_BUCKET"]) { $EnvContent["GCS_BUCKET"] } else { "econz-rag-assets" }
$GoogleRedirectUri = if ($EnvContent["GOOGLE_REDIRECT_URI"]) { $EnvContent["GOOGLE_REDIRECT_URI"] } else { "https://${ServiceName}-561837147525.${Region}.run.app/api/drive/callback" }
$EnvVars = "CLOUD_SQL_CONNECTION_NAME=${CloudSqlInstance},DB_USER=${DbUser},DB_NAME=${DbName},GCS_BUCKET=${GcsBucket},GOOGLE_CLOUD_PROJECT=${ProjectId},REP_NAME=Econz Sales Team,REP_TITLE=Account Executive,REP_EMAIL=sales@econz.com,ENRICH_COMPANY_WITH_AI=true,GOOGLE_REDIRECT_URI=${GoogleRedirectUri}"

# Public Firebase web config (not secret). The server has no built-in defaults, so without these
# /api/firebase-config returns 503 and nobody can sign in.
foreach ($k in "FIREBASE_API_KEY","FIREBASE_AUTH_DOMAIN","FIREBASE_PROJECT_ID","FIREBASE_APP_ID","FIREBASE_STORAGE_BUCKET","FIREBASE_MESSAGING_SENDER_ID") {
    if ($EnvContent[$k]) { $EnvVars += ",$k=$($EnvContent[$k])" }
}
foreach ($k in "FIREBASE_API_KEY","FIREBASE_AUTH_DOMAIN","FIREBASE_PROJECT_ID","FIREBASE_APP_ID") {
    if (-not $EnvContent[$k]) {
        Write-Host "  ERROR: $k is missing from .env - the deployed app could not sign users in." -ForegroundColor Red
        exit 1
    }
}

# Secrets are mounted from Secret Manager (never as plain environment variables). Only secrets that
# actually exist are mounted, so a missing optional one cannot break `gcloud run deploy`.
function Test-SecretExists([string]$Name) {
    gcloud secrets describe $Name --project=$ProjectId 2>$null | Out-Null
    return ($LASTEXITCODE -eq 0)
}
$SecretNames = "GEMINI_API_KEY","DB_PASS","DATABASE_URL","GOOGLE_CLIENT_ID","GOOGLE_CLIENT_SECRET","DRIVE_TOKEN_ENCRYPTION_KEY","LINK_SIGNING_SECRET"
$Mounted = @()
foreach ($n in $SecretNames) {
    if (Test-SecretExists $n) { $Mounted += "$n=${n}:latest" } else { Write-Host "  (secret $n not found in Secret Manager - not mounted)" -ForegroundColor DarkYellow }
}
foreach ($required in "GEMINI_API_KEY","DB_PASS","LINK_SIGNING_SECRET") {
    if (-not (Test-SecretExists $required)) {
        Write-Host "  ERROR: required secret $required does not exist in Secret Manager." -ForegroundColor Red
        exit 1
    }
}
# With Google OAuth configured the app refuses to start without the token-encryption key.
if ((Test-SecretExists "GOOGLE_CLIENT_ID") -and -not (Test-SecretExists "DRIVE_TOKEN_ENCRYPTION_KEY")) {
    Write-Host "  ERROR: GOOGLE_CLIENT_ID is set but secret DRIVE_TOKEN_ENCRYPTION_KEY is missing (the server would fail to start)." -ForegroundColor Red
    exit 1
}
$SecretFlags = $Mounted -join ","

$TrafficFlags = if ($NoTraffic) { @("--no-traffic", "--tag=candidate") } else { @() }

gcloud run deploy $ServiceName `
    --source . `
    --quiet `
    @TrafficFlags `
    --project=$ProjectId `
    --region=$Region `
    --allow-unauthenticated `
    --add-cloudsql-instances="$CloudSqlInstance" `
    --set-secrets="$SecretFlags" `
    --set-env-vars="$EnvVars" `
    --memory=4Gi `
    --cpu=2 `
    --min-instances=1 `
    --max-instances=$MaxInstances `
    --port=8080

if ($LASTEXITCODE -ne 0) {
    Write-Host "  ERROR: gcloud run deploy failed (exit $LASTEXITCODE); nothing was changed." -ForegroundColor Red
    exit 1
}

# 6. Route 100% traffic to newest revision (skipped for a -NoTraffic deploy)
if ($NoTraffic) {
    Write-Host "[6/6] -NoTraffic: the new revision is deployed but not live." -ForegroundColor Yellow
    Write-Host "  Test it at: https://candidate---${ServiceName}-dwoyag27wq-el.a.run.app  (see 'gcloud run services describe' for the tag URL)" -ForegroundColor Yellow
    exit 0
}
Write-Host "[6/6] Routing 100% traffic to the latest revision..." -ForegroundColor Green
gcloud run services update-traffic $ServiceName --to-latest --region=$Region --project=$ProjectId --quiet

$ServiceUrl = "https://${ServiceName}-${ProjectNumber}.${Region}.run.app"

Write-Host "========================================================" -ForegroundColor Green
Write-Host "  DEPLOYMENT SUCCESSFUL!" -ForegroundColor Green
Write-Host "  Public URL: $ServiceUrl" -ForegroundColor Green
Write-Host "========================================================" -ForegroundColor Green
