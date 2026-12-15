<#
.SYNOPSIS
    Safe, pull-only PAISA updater for Windows Task Scheduler (C:\Projects\PAISA-Deploy).

.DESCRIPTION
    Matches the existing production Compose stack (project "paisa-prod" using
    docker-compose.prod.yml in C:\Projects\PAISA-Deploy, containers paisa-prod-paisa-*-1).
    Pulls prebuilt GHCR images for paisa-api, paisa-worker, and paisa-web, skips when
    any dashboard job is running or queued, deploys the exact commit SHA atomically via
    Docker Compose (--no-build --no-deps), health-checks /health plus served pages
    (/ and /research/), and automatically rolls back to the previous SHA on failure.

    Safety invariants:
    - Pulls images only; never builds on the server.
    - Scoped strictly to Compose project "paisa-prod" and services paisa-api, paisa-worker, paisa-web.
    - Uses --no-deps and never updates, recreates, or restarts cloudflared or any other container.
    - Skips deployment while a control-panel job is running or queued in /state/control.sqlite3.
    - Never runs any prune command and never restarts Docker or WSL.
    - Never prints or logs secrets from .env.

.PARAMETER DeployDir
    Deployment directory containing docker-compose.prod.yml, deploy/docker-compose.ghcr.yml, and .env.
    Defaults to C:\Projects\PAISA-Deploy.

.PARAMETER ProjectName
    Docker Compose project name. Defaults to "paisa-prod" (must match the live stack).

.PARAMETER ComposeFile
    Base production compose filename inside DeployDir. Defaults to "docker-compose.prod.yml".

.PARAMETER TargetTag
    Image tag to check/pull initially. Defaults to "latest".

.PARAMETER WebLoopbackUrl
    Loopback URL where paisa-web is published. Defaults to "http://127.0.0.1:8089".

.PARAMETER BasePath
    Served dashboard base path. Defaults to "/research".

.PARAMETER UseGpu
    Include docker-compose.gpu.yml when starting services.

.PARAMETER HealthTimeoutSeconds
    Maximum seconds to wait for container, API, and served-page health checks.

.PARAMETER DryRun
    Log planned actions without pulling or modifying running containers.
#>
[CmdletBinding()]
param(
    [string]$DeployDir = "C:\Projects\PAISA-Deploy",
    [string]$ProjectName = "paisa-prod",
    [string]$ComposeFile = "docker-compose.prod.yml",
    [string]$TargetTag = "latest",
    [string]$WebLoopbackUrl = "http://127.0.0.1:8089",
    [string]$BasePath = "/research",
    [switch]$UseGpu,
    [int]$HealthTimeoutSeconds = 90,
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$AppServices = @("paisa-api", "paisa-worker", "paisa-web")
$LogDir = Join-Path $DeployDir "logs"
$StateDir = Join-Path $DeployDir "state"
$LogFile = Join-Path $LogDir "update-paisa.log"
$DeployedTagFile = Join-Path $StateDir "deployed_image_tag.txt"
$LockFile = Join-Path $StateDir "update-paisa.lock"

function Write-Log {
    param(
        [Parameter(Mandatory = $true)][string]$Message,
        [ValidateSet("INFO", "WARN", "ERROR")][string]$Level = "INFO"
    )
    $stamp = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
    $line = "[$stamp] [$Level] $Message"
    Write-Output $line
    if (Test-Path $LogDir) {
        Add-Content -Path $LogFile -Value $line -Encoding UTF8
    }
}

function Get-EnvFileValue {
    param(
        [Parameter(Mandatory = $true)][string]$EnvPath,
        [Parameter(Mandatory = $true)][string]$Key,
        [string]$Default = ""
    )
    if (-not (Test-Path $EnvPath)) { return $Default }
    foreach ($raw in Get-Content -Path $EnvPath -Encoding UTF8) {
        $line = $raw.Trim()
        if (-not $line -or $line.StartsWith("#")) { continue }
        if ($line -match "^$([regex]::Escape($Key))\s*=\s*(.*)$") {
            return $Matches[1].Trim().Trim('"').Trim("'")
        }
    }
    return $Default
}

function Get-ComposeBaseArgs {
    param([switch]$BaseOnly)
    $composeArgs = @(
        "compose",
        "-p", $ProjectName,
        "-f", (Join-Path $DeployDir $ComposeFile)
    )
    if (-not $BaseOnly) {
        $composeArgs += @("-f", (Join-Path $DeployDir "deploy\docker-compose.ghcr.yml"))
    }
    if ($UseGpu) {
        $gpuFile = Join-Path $DeployDir "docker-compose.gpu.yml"
        if (-not (Test-Path $gpuFile)) {
            throw "Requested -UseGpu but $gpuFile does not exist."
        }
        $composeArgs += @("-f", $gpuFile)
    }
    return $composeArgs
}

function Invoke-DockerCapture {
    param([Parameter(Mandatory = $true)][string[]]$Arguments)
    $prevPref = $ErrorActionPreference
    try {
        $ErrorActionPreference = "Continue"
        $output = & docker @Arguments 2>&1
        $code = $LASTEXITCODE
        return [pscustomobject]@{
            ExitCode = $code
            Output   = (($output | ForEach-Object { "$_" }) -join "`n").Trim()
        }
    } finally {
        $ErrorActionPreference = $prevPref
    }
}

function Invoke-Docker {
    param([Parameter(Mandatory = $true)][string[]]$Arguments)
    $res = Invoke-DockerCapture -Arguments $Arguments
    if ($res.ExitCode -ne 0) {
        throw "docker $($Arguments -join ' ') failed (exit $($res.ExitCode)): $($res.Output)"
    }
    return $res.Output
}

function Get-RunningApiRevision {
    $prodPath = Join-Path $DeployDir $ComposeFile
    if (-not (Test-Path $prodPath)) { return $null }
    $baseArgs = Get-ComposeBaseArgs -BaseOnly
    $psRes = Invoke-DockerCapture -Arguments ($baseArgs + @("ps", "-q", "paisa-api"))
    $cid = ($psRes.Output -split "`r?`n" | Where-Object { $_.Trim() } | Select-Object -First 1)
    if ($psRes.ExitCode -ne 0 -or -not $cid) { return $null }
    $revRes = Invoke-DockerCapture -Arguments @("inspect", "--format", '{{index .Config.Labels "org.opencontainers.image.revision"}}', $cid.Trim())
    if ($revRes.ExitCode -eq 0 -and $revRes.Output -match "^[0-9a-f]{40}$") {
        return $revRes.Output
    }
    return $null
}

function Get-ImageRevision {
    param([Parameter(Mandatory = $true)][string]$ImageRef)
    $revRes = Invoke-DockerCapture -Arguments @("image", "inspect", "--format", '{{index .Config.Labels "org.opencontainers.image.revision"}}', $ImageRef)
    if ($revRes.ExitCode -eq 0 -and $revRes.Output -match "^[0-9a-f]{40}$") {
        return $revRes.Output
    }
    return $null
}

function Get-ActiveDashboardJob {
    $prodPath = Join-Path $DeployDir $ComposeFile
    if (-not (Test-Path $prodPath)) { return $null }
    $baseArgs = Get-ComposeBaseArgs -BaseOnly
    $psRes = Invoke-DockerCapture -Arguments ($baseArgs + @("ps", "-q", "paisa-api"))
    $cid = ($psRes.Output -split "`r?`n" | Where-Object { $_.Trim() } | Select-Object -First 1)
    if ($psRes.ExitCode -ne 0 -or -not $cid) { return $null }

    $py = "import os, sqlite3, sys; p = os.getenv('PAISA_CONTROL_DB', '/state/control.sqlite3'); " +
          "sys.exit(0) if not os.path.exists(p) else None; " +
          "conn = sqlite3.connect('file:' + p + '?mode=ro', uri=True, timeout=5); " +
          "row = conn.execute(""SELECT job_id, job_type, status FROM jobs WHERE status IN ('running', 'queued') LIMIT 1"").fetchone(); " +
          "print(f'{row[0]} ({row[1]}: {row[2]})') if row else None; " +
          "sys.exit(42 if row else 0)"
    $res = Invoke-DockerCapture -Arguments ($baseArgs + @("exec", "-T", "paisa-api", "python", "-c", $py))
    if ($res.ExitCode -eq 42) {
        return $res.Output
    }
    return $null
}

function Test-HttpPageOk {
    param(
        [Parameter(Mandatory = $true)][string]$Url,
        [int[]]$AllowedStatusCodes = @(200)
    )
    try {
        $req = [System.Net.HttpWebRequest]::Create($Url)
        $req.Method = "GET"
        $req.Timeout = 5000
        $req.AllowAutoRedirect = $false
        $resp = $req.GetResponse()
        try {
            $code = [int]$resp.StatusCode
            return ($AllowedStatusCodes -contains $code)
        } finally {
            $resp.Close()
        }
    } catch [System.Net.WebException] {
        if ($_.Exception.Response) {
            $code = [int]$_.Exception.Response.StatusCode
            return ($AllowedStatusCodes -contains $code)
        }
        return $false
    } catch {
        return $false
    }
}

function Test-PaisaStackHealthy {
    param([int]$TimeoutSeconds = 90)
    $baseArgs = Get-ComposeBaseArgs -BaseOnly
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    $rootUrl = $WebLoopbackUrl.TrimEnd("/") + "/"
    $researchUrl = $WebLoopbackUrl.TrimEnd("/") + "/" + $BasePath.Trim("/") + "/"

    while ((Get-Date) -lt $deadline) {
        try {
            # 1) Verify all 3 app containers are running (not restarting/exited)
            $allRunning = $true
            foreach ($svc in $AppServices) {
                $psRes = Invoke-DockerCapture -Arguments ($baseArgs + @("ps", "-q", $svc))
                $cid = ($psRes.Output -split "`r?`n" | Where-Object { $_.Trim() } | Select-Object -First 1)
                if ($psRes.ExitCode -ne 0 -or -not $cid) { $allRunning = $false; break }
                $stRes = Invoke-DockerCapture -Arguments @("inspect", "--format", "{{.State.Status}}", $cid.Trim())
                if ($stRes.ExitCode -ne 0 -or $stRes.Output -ne "running") {
                    $allRunning = $false
                    break
                }
            }
            if (-not $allRunning) {
                Start-Sleep -Seconds 3
                continue
            }

            # 2) Check API /health inside paisa-api container
            $apiRes = Invoke-DockerCapture -Arguments ($baseArgs + @(
                "exec", "-T", "paisa-api",
                "python", "-c",
                "import urllib.request, sys; r = urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=5); sys.exit(0 if r.status == 200 else 1)"
            ))
            if ($apiRes.ExitCode -ne 0) {
                Start-Sleep -Seconds 3
                continue
            }

            # 3) Check Caddy /health inside paisa-web container
            $webRes = Invoke-DockerCapture -Arguments ($baseArgs + @(
                "exec", "-T", "paisa-web",
                "wget", "-q", "-T", "5", "-O", "/dev/null", "http://127.0.0.1:8080/health"
            ))
            if ($webRes.ExitCode -ne 0) {
                Start-Sleep -Seconds 3
                continue
            }

            # 4) Check served pages on loopback: / (200 or 302 redirect) and /research/ (200)
            if (-not (Test-HttpPageOk -Url $rootUrl -AllowedStatusCodes @(200, 301, 302, 307, 308))) {
                Start-Sleep -Seconds 3
                continue
            }
            if (-not (Test-HttpPageOk -Url $researchUrl -AllowedStatusCodes @(200))) {
                Start-Sleep -Seconds 3
                continue
            }

            return $true
        } catch {
            Start-Sleep -Seconds 3
        }
    }
    return $false
}

function Deploy-PinnedTag {
    param([Parameter(Mandatory = $true)][string]$ImageTag)
    $baseArgs = Get-ComposeBaseArgs
    $prevEnv = $env:PAISA_IMAGE_TAG
    try {
        $env:PAISA_IMAGE_TAG = $ImageTag
        Write-Log "Pulling PAISA images for tag '$ImageTag'..."
        Invoke-Docker -Arguments ($baseArgs + @("pull") + $AppServices) | Out-Null
        Write-Log "Updating PAISA services (--no-build --no-deps) to tag '$ImageTag'..."
        Invoke-Docker -Arguments ($baseArgs + @("up", "-d", "--no-build", "--no-deps") + $AppServices) | Out-Null
    } finally {
        if ($null -eq $prevEnv) {
            Remove-Item Env:\PAISA_IMAGE_TAG -ErrorAction SilentlyContinue
        } else {
            $env:PAISA_IMAGE_TAG = $prevEnv
        }
    }
}

# --- Main execution ---
if (-not (Test-Path $DeployDir)) {
    throw "DeployDir does not exist: $DeployDir"
}
New-Item -ItemType Directory -Force -Path $LogDir, $StateDir | Out-Null

# Acquire exclusive lock so overlapping Task Scheduler runs do not collide
$lockStream = $null
try {
    $lockStream = [System.IO.File]::Open(
        $LockFile,
        [System.IO.FileMode]::OpenOrCreate,
        [System.IO.FileAccess]::ReadWrite,
        [System.IO.FileShare]::None
    )
} catch {
    Write-Log "Another update-paisa.ps1 run is already holding $LockFile; exiting." "WARN"
    exit 0
}

try {
    $envPath = Join-Path $DeployDir ".env"
    $registry = Get-EnvFileValue -EnvPath $envPath -Key "PAISA_REGISTRY" -Default "ghcr.io"
    $owner = (Get-EnvFileValue -EnvPath $envPath -Key "PAISA_REPO_OWNER" -Default "").ToLowerInvariant()
    if (-not $owner) {
        throw "PAISA_REPO_OWNER is missing in $envPath."
    }

    # Skip cleanly if a dashboard control-panel job is currently running or queued
    $activeJob = Get-ActiveDashboardJob
    if ($activeJob) {
        Write-Log "Skipping update because dashboard job is active: $activeJob" "WARN"
        exit 0
    }

    $previousTag = $null
    if (Test-Path $DeployedTagFile) {
        $saved = (Get-Content -Path $DeployedTagFile -Raw -Encoding UTF8).Trim()
        if ($saved) { $previousTag = $saved }
    }
    if (-not $previousTag) {
        $previousTag = Get-RunningApiRevision
    }
    $prevLabel = if ($previousTag) { $previousTag } else { "none" }
    Write-Log "Starting PAISA update check (deployDir=$DeployDir, project=$ProjectName, compose=$ComposeFile, previousTag=$prevLabel)."

    if ($DryRun) {
        Write-Log "[DryRun] Would pull $registry/$owner/paisa-{api,worker,web}:$TargetTag and update $ProjectName (--no-build --no-deps) if revision changed."
        exit 0
    }

    # 1) Pull candidate tag (images only; no build)
    $baseArgs = Get-ComposeBaseArgs
    $prevEnv = $env:PAISA_IMAGE_TAG
    try {
        $env:PAISA_IMAGE_TAG = $TargetTag
        Invoke-Docker -Arguments ($baseArgs + @("pull") + $AppServices) | Out-Null
    } finally {
        if ($null -eq $prevEnv) {
            Remove-Item Env:\PAISA_IMAGE_TAG -ErrorAction SilentlyContinue
        } else {
            $env:PAISA_IMAGE_TAG = $prevEnv
        }
    }

    # 2) Resolve immutable commit SHA from the pulled paisa-api image label
    $apiCandidateRef = "$registry/$owner/paisa-api:$TargetTag"
    $candidateSha = Get-ImageRevision -ImageRef $apiCandidateRef
    $deployTag = if ($candidateSha) { $candidateSha } else { $TargetTag }

    # 3) No-op if already running the same SHA and healthy
    $runningSha = Get-RunningApiRevision
    if ($candidateSha -and $runningSha -and ($candidateSha -eq $runningSha)) {
        if (Test-PaisaStackHealthy -TimeoutSeconds 15) {
            Set-Content -Path $DeployedTagFile -Value $candidateSha -Encoding UTF8 -NoNewline
            Write-Log "Already running healthy revision $candidateSha; no update needed."
            exit 0
        }
        Write-Log "Running revision matches $candidateSha but health check failed; re-applying $deployTag." "WARN"
    }

    # Re-check active jobs right before restarting containers
    $activeJob = Get-ActiveDashboardJob
    if ($activeJob) {
        Write-Log "Skipping container swap because dashboard job started during pull: $activeJob" "WARN"
        exit 0
    }

    # 4) Deploy pinned SHA atomically across api, worker, web (never touches cloudflared)
    try {
        Deploy-PinnedTag -ImageTag $deployTag
        Write-Log "Waiting up to ${HealthTimeoutSeconds}s for PAISA health checks (/health, /, $BasePath/)..."
        $healthy = Test-PaisaStackHealthy -TimeoutSeconds $HealthTimeoutSeconds
        if (-not $healthy) {
            throw "PAISA stack failed health checks within ${HealthTimeoutSeconds}s after deploying '$deployTag'."
        }
        Set-Content -Path $DeployedTagFile -Value $deployTag -Encoding UTF8 -NoNewline
        Write-Log "Deployment succeeded and passed health checks (tag=$deployTag)."
        exit 0
    } catch {
        $deployErr = $_.Exception.Message
        Write-Log "Deployment of '$deployTag' failed: $deployErr" "ERROR"

        if ($previousTag -and ($previousTag -ne $deployTag)) {
            Write-Log "Rolling back PAISA services to previous tag '$previousTag'..." "WARN"
            try {
                Deploy-PinnedTag -ImageTag $previousTag
                $rbHealthy = Test-PaisaStackHealthy -TimeoutSeconds $HealthTimeoutSeconds
                if ($rbHealthy) {
                    Set-Content -Path $DeployedTagFile -Value $previousTag -Encoding UTF8 -NoNewline
                    Write-Log "Rollback to '$previousTag' succeeded and passed health checks." "WARN"
                } else {
                    Write-Log "Rollback to '$previousTag' did NOT pass health checks!" "ERROR"
                }
            } catch {
                Write-Log "Rollback to '$previousTag' threw an error: $($_.Exception.Message)" "ERROR"
            }
        } else {
            Write-Log "No previous GHCR tag; restoring the locally built images from $ComposeFile (no pull, no build)..." "WARN"
            try {
                $baseOnly = Get-ComposeBaseArgs -BaseOnly
                Invoke-Docker -Arguments ($baseOnly + @("up", "-d", "--no-build", "--no-deps") + $AppServices) | Out-Null
                if (Test-PaisaStackHealthy -TimeoutSeconds $HealthTimeoutSeconds) {
                    Write-Log "Restored the locally built images and they pass health checks." "WARN"
                } else {
                    Write-Log "Restored local images did NOT pass health checks; manual recovery needed." "ERROR"
                }
            } catch {
                Write-Log "Restoring local images threw an error: $($_.Exception.Message)" "ERROR"
            }
        }
        exit 1
    }
} finally {
    if ($null -ne $lockStream) {
        $lockStream.Dispose()
    }
}
