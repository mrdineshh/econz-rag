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
    [int]$MaxInstances = 1,
    # A release needs a complete release-gate run that passed on exactly this code (scripts/run_conversation_eval.py).
    # Skipping the check is for an emergency only and is announced.
    [switch]$SkipGateCheck,
    # The reranker the service runs with (none | llm | vertex). The deploy REPLACES all environment settings, so it must be named
    # here or a rebuild would silently switch the live reranker off. "vertex" is what production runs (Google's Ranking API; it keeps
    # the normal order if the call fails).
    [string]$Reranker = "vertex",
    # Who may sign in (verified email domains) and who is an administrator. Both are set on every deploy, because the deploy replaces all
    # environment settings. An empty -AllowedDomains would let any Google account in.
    [string]$AllowedDomains = "econz.net,demo.econz.net",
    [string]$AdminEmails = "vaishnavi.n@econz.net,dinesh.h@econz.net,sujeeth.k@econz.net",
    # The admin's "Ingest all" runs in the background inside the service. Cloud Run normally throttles the CPU of an instance that is
    # not answering a request, which would make that run crawl, so CPU stays allocated. (Billing is then for the instance's whole
    # lifetime; with min-instances=1 the instance already exists all the time.) -ThrottleCpu goes back to the cheaper default.
    [switch]$ThrottleCpu,       # kept so old command lines still work: throttled CPU is now the DEFAULT (it is what the service runs with)
    # Keep the CPU allocated all the time (billed for the whole life of the instance). Off by default: the owner chose throttled CPU to keep
    # the cost down. A background ingestion from the admin panel still runs (about 3 minutes with throttled CPU).
    [switch]$AlwaysCpu,
    # One command from build to live: deploy WITHOUT traffic, check that the revision is ready and answers, and only then move 100% of the
    # traffic to it and remove the old tags (a tagged revision is kept warm and billed even with no traffic). If any check fails the new
    # revision stays at 0% and nothing live changes. Use it only when you have decided to go live.
    [switch]$Promote,
    # Smart retrieval (src/conversation/need_reader.py): one model call reads what the person needs before the library is searched.
    # Off unless named here, because the deploy replaces all settings. It runs on Vertex AI as the service account (no key).
    [switch]$SmartRetrieval,
    # The pipeline profile the service runs (src/config.py RAG_PROFILE): "v2" is the redesigned pipeline as a whole (smart retrieval, natural answers,
    # claim-level verification, advisory scope check, adaptive context), "legacy" restores the earlier behaviour in one step. Name the SAME profile the
    # release gate was run with (RAG_PROFILE=v2 python scripts/run_conversation_eval.py): the gate report records it. Empty = each setting's own default.
    [ValidateSet("", "v2", "legacy")]
    [string]$Profile = ""
)

# The project's own Python when there is one (the gate check needs the project's packages), else whatever is on the path.
$VenvPython = Join-Path (Split-Path -Parent $PSScriptRoot) ".venv\Scripts\python.exe"
$Py = if (Test-Path $VenvPython) { $VenvPython } else { "python" }

# 0. Release gate: refuse to build code that has not passed the whole-conversation evaluation.
if ($SkipGateCheck) {
    Write-Host "WARNING: -SkipGateCheck: deploying WITHOUT a passing release-gate run for this code." -ForegroundColor Red
} else {
    & $Py (Join-Path $PSScriptRoot "check_release_gate.py")
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Nothing was built or deployed. Run: python scripts/run_conversation_eval.py (or scripts/release_check.ps1), then deploy again." -ForegroundColor Red
        exit 1
    }
}

# 0b. gcloud must be signed in BEFORE anything else. Otherwise every check below reads the login failure as "that does not exist" (it once
# tried to create all the secrets again) and the run fails in confusing ways.
gcloud auth print-access-token --quiet 2>$null | Out-Null
if ($LASTEXITCODE -ne 0) {
    Write-Host "gcloud is not signed in, or its login has expired (a login expires after a while and cannot be renewed from a script)." -ForegroundColor Red
    Write-Host "Run this in a terminal, sign in with the account that owns the project, then run this script again:" -ForegroundColor Red
    Write-Host "    gcloud auth login" -ForegroundColor Yellow
    Write-Host "Nothing was built, changed or deployed." -ForegroundColor Red
    exit 1
}
Write-Host "gcloud account: $(gcloud config get-value account 2>$null)" -ForegroundColor DarkGray

Write-Host "========================================================" -ForegroundColor Cyan
Write-Host "  Deploying Econz RAG Assistant to Google Cloud Run" -ForegroundColor Cyan
Write-Host "  Project ID : $ProjectId" -ForegroundColor Cyan
Write-Host "  Region     : $Region" -ForegroundColor Cyan
Write-Host "  Service    : $ServiceName" -ForegroundColor Cyan
Write-Host "========================================================" -ForegroundColor Cyan

# 1. Set Active GCP Project
Write-Host "[1/6] Setting active GCP project..." -ForegroundColor Yellow
gcloud config set project $ProjectId

# What is live right now (read-only). Printed at the end as the rollback command, and used to warn about settings this deploy would drop.
function Get-ServiceJson {
    try {
        $raw = gcloud run services describe $ServiceName --region=$Region --project=$ProjectId --format=json 2>$null | Out-String
        if ($raw.Trim()) { return ($raw | ConvertFrom-Json) }
    } catch { }
    return $null
}
$Before = Get-ServiceJson
$LiveBefore = ""
if ($Before) {
    $live = $Before.status.traffic | Where-Object { $_.percent -eq 100 } | Select-Object -First 1
    if ($live) { $LiveBefore = $live.revisionName }
    Write-Host "  Live revision now: $LiveBefore" -ForegroundColor DarkGray
}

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

# Google's Ranking API (RERANKER=vertex) needs this. Without it the service keeps working (it falls back to the normal order) but the
# reranker silently does nothing. Adding a role the account already has changes nothing.
if ($Reranker -eq "vertex") {
    gcloud projects add-iam-policy-binding $ProjectId `
        --member="serviceAccount:$ComputeSA" `
        --role="roles/discoveryengine.viewer"
}

# 5. Build and Deploy to Cloud Run
Write-Host "[5/6] Building container and deploying to Cloud Run..." -ForegroundColor Yellow
$CloudSqlInstance = if ($EnvContent["CLOUD_SQL_CONNECTION_NAME"]) { $EnvContent["CLOUD_SQL_CONNECTION_NAME"] } else { "${ProjectId}:${Region}:rag-db" }
$DbUser = if ($EnvContent["DB_USER"]) { $EnvContent["DB_USER"] } else { "postgres" }
$DbName = if ($EnvContent["DB_NAME"]) { $EnvContent["DB_NAME"] } else { "postgres" }
$GcsBucket = if ($EnvContent["GCS_BUCKET"]) { $EnvContent["GCS_BUCKET"] } else { "econz-rag-assets" }
$GoogleRedirectUri = if ($EnvContent["GOOGLE_REDIRECT_URI"]) { $EnvContent["GOOGLE_REDIRECT_URI"] } else { "https://${ServiceName}-561837147525.${Region}.run.app/api/drive/callback" }
$EnvVars = "CLOUD_SQL_CONNECTION_NAME=${CloudSqlInstance},DB_USER=${DbUser},DB_NAME=${DbName},GCS_BUCKET=${GcsBucket},GOOGLE_CLOUD_PROJECT=${ProjectId},REP_NAME=Econz Sales Team,REP_TITLE=Account Executive,REP_EMAIL=sales@econz.com,ENRICH_COMPANY_WITH_AI=true,GOOGLE_REDIRECT_URI=${GoogleRedirectUri},RERANKER=${Reranker}"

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

# The two access settings hold commas, which --set-env-vars uses to separate settings. So the settings are passed with "##" as the
# separator instead (gcloud's "^##^" prefix says so).
$EnvPairs = @($EnvVars -split ',(?=[A-Za-z_][A-Za-z0-9_]*=)')
$EnvPairs += "ALLOWED_EMAIL_DOMAINS=$AllowedDomains"
$EnvPairs += "ADMIN_EMAILS=$AdminEmails"
if ($SmartRetrieval) { $EnvPairs += "SMART_RETRIEVAL=true" }
if ($Profile) { $EnvPairs += "RAG_PROFILE=$Profile" }
$EnvArg = "^##^" + ($EnvPairs -join "##")
Write-Host "  Sign-in limited to: $AllowedDomains" -ForegroundColor DarkGray
Write-Host "  Administrators    : $AdminEmails" -ForegroundColor DarkGray

# --set-env-vars REPLACES every setting on the service. Say so when that would remove one somebody set by hand (a model name, a switch...).
if ($Before) {
    $onService = @($Before.spec.template.spec.containers[0].env | ForEach-Object { $_.name })
    $willSet = @($EnvPairs | ForEach-Object { ($_ -split '=', 2)[0] }) + @($Mounted | ForEach-Object { ($_ -split '=', 2)[0] })
    $dropped = @($onService | Where-Object { $willSet -notcontains $_ })
    if ($dropped.Count -gt 0) {
        Write-Host "  WARNING: this deploy will REMOVE these settings from the service: $($dropped -join ', ')" -ForegroundColor Red
        Write-Host "           If any of them is needed, add it to `$EnvVars in this script first (Ctrl+C now to stop)." -ForegroundColor Red
        Start-Sleep -Seconds 8
    }
}

$TrafficFlags = if ($NoTraffic -or $Promote) { @("--no-traffic", "--tag=candidate") } else { @() }
# (typed as an array on purpose: a single string would be splatted one character at a time)
[string[]]$CpuFlags = if ($AlwaysCpu) { "--no-cpu-throttling" } else { "--cpu-throttling" }

gcloud run deploy $ServiceName `
    --source . `
    --quiet `
    @TrafficFlags `
    @CpuFlags `
    --project=$ProjectId `
    --region=$Region `
    --allow-unauthenticated `
    --add-cloudsql-instances="$CloudSqlInstance" `
    --set-secrets="$SecretFlags" `
    --set-env-vars="$EnvArg" `
    --memory=4Gi `
    --cpu=2 `
    --min-instances=1 `
    --max-instances=$MaxInstances `
    --port=8080

if ($LASTEXITCODE -ne 0) {
    Write-Host "  ERROR: gcloud run deploy failed (exit $LASTEXITCODE); nothing was changed." -ForegroundColor Red
    exit 1
}

# What was created (read-only): is the new revision ready, with the settings we meant, and does it answer? Then how to go back.
$After = Get-ServiceJson
$NewRevision = if ($After) { $After.status.latestCreatedRevisionName } else { "" }
$CandidateUrl = ""
if ($After) {
    $tagged = $After.status.traffic | Where-Object { $_.tag -eq "candidate" } | Select-Object -First 1
    if ($tagged -and $tagged.url) { $CandidateUrl = $tagged.url }
}
if ($NewRevision) {
    Write-Host ""
    Write-Host "  New revision : $NewRevision" -ForegroundColor Cyan
    try {
        $rev = (gcloud run revisions describe $NewRevision --region=$Region --project=$ProjectId --format=json 2>$null | Out-String | ConvertFrom-Json)
        $ready = ($rev.status.conditions | Where-Object { $_.type -eq "Ready" }).status
        $rr = ($rev.spec.containers[0].env | Where-Object { $_.name -eq "RERANKER" }).value
        $cpu = $rev.metadata.annotations.'run.googleapis.com/cpu-throttling'
        Write-Host "  Ready        : $ready   RERANKER=$rr   cpu-throttling=$cpu" -ForegroundColor Cyan
    } catch { Write-Host "  (could not read the revision details)" -ForegroundColor DarkYellow }
}

# 6. Route 100% traffic to newest revision (skipped for a -NoTraffic deploy)
if ($NoTraffic -or $Promote) {
    Write-Host "[6/6] the new revision is deployed but not live yet." -ForegroundColor Yellow
    $HealthOk = $false
    if ($CandidateUrl) {
        Write-Host "  Test it at   : $CandidateUrl" -ForegroundColor Yellow
        try {
            $health = (Invoke-WebRequest -Uri "$CandidateUrl/api/health" -UseBasicParsing -TimeoutSec 60).Content
            Write-Host "  Health check : $health" -ForegroundColor Green
            $HealthOk = ($health -match '"status"\s*:\s*"ok"')
        } catch { Write-Host "  Health check FAILED: $($_.Exception.Message)" -ForegroundColor Red }
        $hostName = ([Uri]$CandidateUrl).Host
        Write-Host "  Sign-in works only on approved addresses. If you cannot sign in there, add this to Firebase > Authentication > Settings > Authorized domains: $hostName" -ForegroundColor Yellow
    } else {
        Write-Host "  (see 'gcloud run services describe $ServiceName --region=$Region' for the tag URL)" -ForegroundColor Yellow
    }
    Write-Host "  Go live      : gcloud run services update-traffic $ServiceName --to-revisions=$NewRevision=100 --region=$Region --project=$ProjectId" -ForegroundColor Yellow
    if ($LiveBefore) {
        Write-Host "  Roll back    : gcloud run services update-traffic $ServiceName --to-revisions=$LiveBefore=100 --region=$Region --project=$ProjectId" -ForegroundColor Yellow
    }
    Write-Host "  (An index made live from the admin panel is kept in the bucket and survives a revision change; undo it in the panel with 'Roll back'.)" -ForegroundColor DarkGray

    if ($Promote) {
        $ready = $false
        try { $ready = (($rev.status.conditions | Where-Object { $_.type -eq "Ready" }).status -eq "True") } catch { }
        if ($NewRevision -and $ready -and $HealthOk) {
            Write-Host "  -Promote: the revision is ready and healthy. Moving 100% of the traffic to $NewRevision ..." -ForegroundColor Cyan
            gcloud run services update-traffic $ServiceName --to-revisions="$NewRevision=100" --region=$Region --project=$ProjectId --quiet
            if ($LASTEXITCODE -ne 0) { Write-Host "  Moving the traffic FAILED. The live version is unchanged." -ForegroundColor Red; exit 1 }
            # A tagged revision is kept warm (and billed) even with no traffic: drop every tag, so only the live revision runs.
            $now = Get-ServiceJson
            $tags = @($now.status.traffic | Where-Object { $_.tag } | ForEach-Object { $_.tag })
            if ($tags.Count -gt 0) {
                $removeArg = "--remove-tags=" + ($tags -join ",")        # one argument (an inline expression would be split in two)
                gcloud run services update-traffic $ServiceName $removeArg --region=$Region --project=$ProjectId --quiet
            }
            Write-Host "  LIVE: $NewRevision serves 100% of the traffic. Old tags removed: $($tags -join ', ')" -ForegroundColor Green
            if ($LiveBefore) { Write-Host "  Roll back: gcloud run services update-traffic $ServiceName --to-revisions=$LiveBefore=100 --region=$Region --project=$ProjectId" -ForegroundColor Green }
            exit 0
        }
        Write-Host "  -Promote: NOT promoted (ready=$ready, healthy=$HealthOk). The new revision stays at 0% and nothing live changed." -ForegroundColor Red
        exit 1
    }
    exit 0
}
Write-Host "[6/6] Routing 100% traffic to the latest revision..." -ForegroundColor Green
gcloud run services update-traffic $ServiceName --to-latest --region=$Region --project=$ProjectId --quiet

$ServiceUrl = "https://${ServiceName}-${ProjectNumber}.${Region}.run.app"

Write-Host "========================================================" -ForegroundColor Green
Write-Host "  DEPLOYMENT SUCCESSFUL!" -ForegroundColor Green
Write-Host "  Public URL: $ServiceUrl" -ForegroundColor Green
if ($LiveBefore) { Write-Host "  Roll back : gcloud run services update-traffic $ServiceName --to-revisions=$LiveBefore=100 --region=$Region --project=$ProjectId" -ForegroundColor Green }
Write-Host "========================================================" -ForegroundColor Green
