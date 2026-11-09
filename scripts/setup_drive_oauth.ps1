# scripts/setup_drive_oauth.ps1
# One-shot script to configure Google Drive OAuth credentials for Cloud Run.
# Run AFTER setting GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET in .env
# This patches the live Cloud Run service — no container rebuild needed.

param (
    [string]$ProjectId = "testing-vaishnavi",
    [string]$Region = "asia-south1",
    [string]$ServiceName = "econz-rag-assistant"
)

$ServiceUrl = "https://${ServiceName}-561837147525.${Region}.run.app"
$RedirectUri = "${ServiceUrl}/api/drive/callback"

Write-Host "`n============================================================" -ForegroundColor Cyan
Write-Host "  Google Drive OAuth Setup -- Econz RAG Assistant" -ForegroundColor Cyan
Write-Host "  Project  : $ProjectId" -ForegroundColor Cyan
Write-Host "  Service  : $ServiceName ($Region)" -ForegroundColor Cyan
Write-Host "  Redirect : $RedirectUri" -ForegroundColor Cyan
Write-Host "============================================================`n" -ForegroundColor Cyan

# Read .env
$EnvContent = @{}
if (Test-Path ".env") {
    Get-Content ".env" | ForEach-Object {
        if ($_ -match "^\s*([^#=]+)\s*=\s*(.*)$") {
            $EnvContent[$matches[1].Trim()] = $matches[2].Trim()
        }
    }
}

$ClientId     = $EnvContent["GOOGLE_CLIENT_ID"]
$ClientSecret = $EnvContent["GOOGLE_CLIENT_SECRET"]

if (-not $ClientId -or $ClientId -eq "") {
    Write-Host "[ERROR] GOOGLE_CLIENT_ID is not set in .env" -ForegroundColor Red
    Write-Host "Please fill in GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET in .env and re-run." -ForegroundColor Yellow
    exit 1
}

if (-not $ClientSecret -or $ClientSecret -eq "") {
    Write-Host "[ERROR] GOOGLE_CLIENT_SECRET is not set in .env" -ForegroundColor Red
    exit 1
}

$utf8NoBom = New-Object System.Text.UTF8Encoding($false)

Write-Host "[1/3] Syncing GOOGLE_CLIENT_ID to Secret Manager..." -ForegroundColor Yellow
gcloud secrets describe GOOGLE_CLIENT_ID --project=$ProjectId 2>$null
if ($LASTEXITCODE -ne 0) {
    gcloud secrets create GOOGLE_CLIENT_ID --replication-policy="automatic" --project=$ProjectId
}
$tmp = [System.IO.Path]::GetTempFileName()
[System.IO.File]::WriteAllText($tmp, $ClientId.Trim(), $utf8NoBom)
gcloud secrets versions add GOOGLE_CLIENT_ID --data-file=$tmp --project=$ProjectId --quiet
Remove-Item $tmp -Force
Write-Host "  [OK] GOOGLE_CLIENT_ID synced." -ForegroundColor Green

Write-Host "[2/3] Syncing GOOGLE_CLIENT_SECRET to Secret Manager..." -ForegroundColor Yellow
gcloud secrets describe GOOGLE_CLIENT_SECRET --project=$ProjectId 2>$null
if ($LASTEXITCODE -ne 0) {
    gcloud secrets create GOOGLE_CLIENT_SECRET --replication-policy="automatic" --project=$ProjectId
}
$tmp = [System.IO.Path]::GetTempFileName()
[System.IO.File]::WriteAllText($tmp, $ClientSecret.Trim(), $utf8NoBom)
gcloud secrets versions add GOOGLE_CLIENT_SECRET --data-file=$tmp --project=$ProjectId --quiet
Remove-Item $tmp -Force
Write-Host "  [OK] GOOGLE_CLIENT_SECRET synced." -ForegroundColor Green

Write-Host "[3/3] Patching Cloud Run service with Drive secrets and redirect URI..." -ForegroundColor Yellow

# --update-secrets ADDS/changes only these two. (--set-secrets would replace the service's whole
# secret list and silently unmount the others, e.g. DRIVE_TOKEN_ENCRYPTION_KEY.)
$DriveSecrets = "GOOGLE_CLIENT_ID=GOOGLE_CLIENT_ID:latest,GOOGLE_CLIENT_SECRET=GOOGLE_CLIENT_SECRET:latest"

gcloud run services update $ServiceName `
    --project=$ProjectId `
    --region=$Region `
    --update-secrets="$DriveSecrets" `
    --update-env-vars="GOOGLE_REDIRECT_URI=$RedirectUri"

Write-Host "`n============================================================" -ForegroundColor Green
Write-Host "  Drive OAuth Credentials Deployed!" -ForegroundColor Green
Write-Host "============================================================" -ForegroundColor Green
Write-Host ""
Write-Host "NEXT STEPS:" -ForegroundColor Yellow
Write-Host "1. In Google Cloud Console, go to:"
Write-Host "   https://console.cloud.google.com/apis/credentials?project=$ProjectId"
Write-Host ""
Write-Host "2. Open your OAuth 2.0 Web Client and verify Authorized Redirect URIs includes:"
Write-Host "   $RedirectUri" -ForegroundColor Cyan
Write-Host ""
Write-Host "3. Configure OAuth consent screen at:"
Write-Host "   https://console.cloud.google.com/apis/credentials/consent?project=$ProjectId"
Write-Host "   - Add scope: https://www.googleapis.com/auth/drive.file"
Write-Host "   - Add test user: vaishnavi.n@econz.net"
Write-Host ""
Write-Host "4. Enable the Google Drive API:"
Write-Host "   https://console.cloud.google.com/apis/library/drive.googleapis.com?project=$ProjectId"
Write-Host ""
Write-Host "5. Open the app and click 'Connect Google Drive':"
Write-Host "   $ServiceUrl" -ForegroundColor Cyan
Write-Host ""
