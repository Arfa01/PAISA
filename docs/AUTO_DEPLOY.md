# PAISA Auto-Deploy (GHCR + Windows Scheduled Updater)

PAISA uses a pull-only continuous delivery model: GitHub Actions builds and publishes
verified container images to GitHub Container Registry (GHCR) only after `CI` passes on
`main`, and a Windows Task Scheduler job on the deployment host (`C:\Projects\PAISA-Deploy`)
pulls those images, updates only the `paisa-prod` app services (`paisa-api`, `paisa-worker`,
`paisa-web`), runs health checks including `/` and `/research/`, and rolls back
automatically to the previous commit SHA if any check fails.

## 1. Image Publishing (GitHub Actions -> GHCR)

Workflow: [`.github/workflows/publish-images.yml`](../.github/workflows/publish-images.yml)

- **Trigger:** Runs via `workflow_run` only after the `CI` workflow finishes with
  `conclusion == 'success'` on a `push` to `main` (plus manual `workflow_dispatch`).
- **Least permissions:** Top-level `contents: read`; only the `publish` job requests
  `packages: write`. Checkout is SHA-pinned with `persist-credentials: false`.
- **Images built & pushed:**
  - `ghcr.io/<owner>/paisa-api` (`deploy/Dockerfile.api`)
  - `ghcr.io/<owner>/paisa-worker` (`deploy/Dockerfile.worker`)
  - `ghcr.io/<owner>/paisa-web` (`deploy/Dockerfile.frontend`, `VITE_BASE_PATH=/`; investor platform at `/`, research dashboard at `/research/`)
- **Tags & labels:** Full 40-char commit `<sha>`, `sha-<12>`, and `latest`, plus OCI label
  `org.opencontainers.image.revision=<sha>`.
- **No secrets, data, or models in images:** `.dockerignore` excludes `.env*`, `data/`,
  `models/`, `runs/`, `artifacts/`, `state/`, `*.sqlite3`, `*.joblib`, `*.keras`, `*.h5`,
  and `*.enc`. The workflow also audits both the checkout and every built image before push.

## 2. Production Compose Stack (`paisa-prod`)

- The server runs Compose project **`paisa-prod`** from `C:\Projects\PAISA-Deploy\docker-compose.prod.yml`
  (containers `paisa-prod-paisa-api-1`, `paisa-prod-paisa-worker-1`, `paisa-prod-paisa-web-1`,
  and `paisa-prod-cloudflared-1`). A secret-free copy lives in
  [`deploy/docker-compose.prod.yml`](../deploy/docker-compose.prod.yml).
- [`deploy/docker-compose.ghcr.yml`](../deploy/docker-compose.ghcr.yml) layers GHCR image
  references over `docker-compose.prod.yml` without modifying `cloudflared` or volumes.
- `paisa-web` binds strictly to `127.0.0.1:8089:8080` for the existing Cloudflared tunnel
  serving `https://paisa.waqasuh.dev/` (investor platform) and `/research/` (research dashboard).
  The tunnel's public hostname must route the whole site (all paths) to `http://127.0.0.1:8089`.

## 3. Exact One-Time Setup Steps

### Step A — GHCR Package Visibility (GitHub)

After the first `Publish Images to GHCR` run completes on `main`, three packages appear
under GitHub -> **Packages** (`paisa-api`, `paisa-worker`, `paisa-web`):

- **Private packages (default / recommended for private repos):** Create a GitHub Personal
  Access Token (classic or fine-grained) with **only `read:packages`** scope so the
  deployment host can pull images without write access.
- **Public packages (optional):** Under each package -> **Package settings** -> **Change
  visibility -> Public**. No PAT is needed for pulls, but verify no private assets are ever
  added to the Dockerfiles.

### Step B — Deployment Files & `.env` (`C:\Projects\PAISA-Deploy`)

1. Copy `deploy\docker-compose.ghcr.yml` and `deploy\update-paisa.ps1` into
   `C:\Projects\PAISA-Deploy\deploy\`. Keep the existing `C:\Projects\PAISA-Deploy\docker-compose.prod.yml`
   and `.env` in place.
2. Add `PAISA_REPO_OWNER=<lowercase-github-owner>` (e.g. `PAISA_REPO_OWNER=arfa01`) to
   `C:\Projects\PAISA-Deploy\.env`.
3. Test with `-DryRun` first (touches zero containers):
   ```powershell
   powershell.exe -NoProfile -ExecutionPolicy Bypass -File C:\Projects\PAISA-Deploy\deploy\update-paisa.ps1 -DryRun
   ```

### Step C — Docker Sign-In Caveat on Windows

Docker Desktop stores registry logins in Windows Credential Manager (`credsStore: desktop.exe`)
**per Windows user account**, and the desktop credential helper can fail in non-interactive
scheduled tasks (`SYSTEM` or "Run whether user is logged on or not"):

- **Option 1 (same interactive user):** Run the Scheduled Task under the **exact same
  Windows user** that runs Docker Desktop and ran:
  ```powershell
  $pat | docker login ghcr.io -u <github-username> --password-stdin
  ```
  Select **"Run only when user is logged on"** if Docker Desktop's credential helper
  requires the interactive session.
- **Option 2 (non-interactive / unattended):** Create a dedicated `DOCKER_CONFIG` directory
  (e.g. `C:\Projects\PAISA-Deploy\state\docker-auth`) restricted via NTFS ACLs (`icacls`)
  to the task user only, put a read-only `read:packages` token there, and set
  `DOCKER_CONFIG` in the scheduled task wrapper so `docker pull` never depends on the GUI
  credential helper.

### Step D — Register the Windows Scheduled Task

Run in an elevated PowerShell prompt (adjust `-User` to the Windows account that owns
the Docker login from Step C; add `-UseGpu` if the host uses `docker-compose.gpu.yml`):

```powershell
$action = New-ScheduledTaskAction `
  -Execute "powershell.exe" `
  -Argument "-NoProfile -ExecutionPolicy Bypass -File C:\Projects\PAISA-Deploy\deploy\update-paisa.ps1"
$trigger = New-ScheduledTaskTrigger `
  -Once -At (Get-Date).AddMinutes(1) `
  -RepetitionInterval (New-TimeSpan -Minutes 15)
$settings = New-ScheduledTaskSettingsSet `
  -MultipleInstances IgnoreNew `
  -StartWhenAvailable `
  -ExecutionTimeLimit (New-TimeSpan -Minutes 10)
Register-ScheduledTask `
  -TaskName "PAISA-AutoDeploy" `
  -Action $action `
  -Trigger $trigger `
  -Settings $settings `
  -Description "Pull-only GHCR updater for PAISA (paisa-prod) with health checks and SHA rollback"
```

## 4. Updater Behavior & Safety Invariants

Script: [`deploy/update-paisa.ps1`](../deploy/update-paisa.ps1)

- **Matches live stack:** Defaults to `-ProjectName "paisa-prod"` and
  `-ComposeFile "docker-compose.prod.yml"` so it updates the existing `paisa-prod-paisa-*-1`
  containers and never starts a second stack.
- **Skips active dashboard jobs:** Queries `/state/control.sqlite3` read-only inside
  `paisa-api` for `status IN ('running', 'queued')` before pulling and again before
  swapping containers; if a job is active, logs it and exits `0`.
- **Pull-only & atomic SHA pinning:** Uses `pull` + `up -d --no-build --no-deps` on
  `paisa-api`, `paisa-worker`, `paisa-web` only. Resolves `org.opencontainers.image.revision`
  so all three services run the exact same commit SHA.
- **Health checks & rollback:** Verifies all three containers are `running`, checks
  `/health` inside `paisa-api` (`:8000`) and `paisa-web` (`:8080`), and checks served
  pages `http://127.0.0.1:8089/` and `http://127.0.0.1:8089/research/`. On failure, rolls
  back to the previous SHA in `state\deployed_image_tag.txt`, re-checks health, logs to
  `logs\update-paisa.log`, and exits non-zero.
- **Host isolation:** Never updates or restarts `cloudflared` or unrelated containers,
  never runs `docker * prune`, and never restarts Docker or WSL.

*Academic simulation; not financial advice.*
