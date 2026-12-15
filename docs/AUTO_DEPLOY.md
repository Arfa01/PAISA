# PAISA Auto-Deploy (GHCR + Windows Scheduled Updater)

PAISA uses a pull-only continuous delivery model: GitHub Actions builds and publishes
verified container images to GitHub Container Registry (GHCR) only after CI passes on
`main`, and a Windows Task Scheduler job on the deployment host (`C:\Projects\PAISA-Deploy`)
pulls those images, updates only the PAISA app services, runs health checks, and rolls
back automatically to the previous commit SHA if health checks fail.

## 1. Image Publishing (GitHub Actions -> GHCR)

Workflow: [`.github/workflows/publish-images.yml`](../.github/workflows/publish-images.yml)

- **Trigger:** Runs automatically via `workflow_run` only after the `CI` workflow finishes
  with `conclusion == 'success'` on a `push` to `main` (plus manual `workflow_dispatch`).
- **Least permissions:** Workflow default is `contents: read`; only the `publish` job
  requests `packages: write`. Checkout uses `persist-credentials: false` and pinned action SHA.
- **Images built & pushed:**
  - `ghcr.io/<owner>/paisa-api` (`deploy/Dockerfile.api`)
  - `ghcr.io/<owner>/paisa-worker` (`deploy/Dockerfile.worker`)
  - `ghcr.io/<owner>/paisa-web` (`deploy/Dockerfile.frontend`, `VITE_BASE_PATH=/admindashboard/`)
- **Tags & labels:** Each image is tagged with the full 40-char commit `<sha>`, `sha-<12>`,
  and `latest`, and carries `org.opencontainers.image.revision=<sha>`.
- **No secrets, data, or models in images:** `.dockerignore` excludes `.env*`, `data/`,
  `models/`, `runs/`, `artifacts/`, `state/`, `*.sqlite3`, `*.joblib`, `*.keras`, `*.h5`,
  and `*.enc`. The workflow also audits both the build context and each built image before
  pushing.

## 2. One-Time Host Setup (`C:\Projects\PAISA-Deploy`)

1. Copy `docker-compose.yml`, `docker-compose.gpu.yml` (if using NVIDIA GPU), and
   `deploy\docker-compose.ghcr.yml` + `deploy\update-paisa.ps1` into `C:\Projects\PAISA-Deploy`.
2. In `C:\Projects\PAISA-Deploy\.env`, set `PAISA_REPO_OWNER=<lowercase-github-owner>`
   alongside the existing PAISA secrets and volume paths (`PAISA_RUNS_DIR`, `PAISA_V0_DIR`,
   `PAISA_NEWS_DIR`, `PAISA_STATE_DIR`).
3. If the GHCR packages are private, log in once as the scheduled-task user using a
   read-only Personal Access Token (`read:packages` scope only):
   ```powershell
   $pat | docker login ghcr.io -u <github-username> --password-stdin
   ```
4. Register a Windows Scheduled Task (for example every 15 minutes):
   ```powershell
   $action = New-ScheduledTaskAction `
     -Execute "powershell.exe" `
     -Argument "-NoProfile -ExecutionPolicy Bypass -File C:\Projects\PAISA-Deploy\deploy\update-paisa.ps1"
   $trigger = New-ScheduledTaskTrigger -Once -At (Get-Date) -RepetitionInterval (New-TimeSpan -Minutes 15)
   Register-ScheduledTask -TaskName "PAISA-AutoDeploy" -Action $action -Trigger $trigger
   ```
   Add `-UseGpu` to the `-Argument` string if the host uses `docker-compose.gpu.yml`.

## 3. Updater Behavior & Safety Invariants

Script: [`deploy/update-paisa.ps1`](../deploy/update-paisa.ps1)

- **Pull-only:** Runs `docker compose ... pull` and `up -d --no-build` — never builds on the host.
- **Atomic SHA pinning:** Reads `org.opencontainers.image.revision` from the pulled `paisa-api`
  image and deploys that exact commit SHA across `paisa-api`, `paisa-worker`, and `paisa-web`.
  If the host is already running that SHA and healthy, it exits cleanly without restarting.
- **Health checks & rollback:** Verifies all three containers are `running` and checks
  `/health` inside `paisa-api` (`:8000`) and `paisa-web` (`:8080`) with zero host ports
  exposed. On failure, automatically pulls/starts the previous SHA from
  `state\deployed_image_tag.txt`, re-checks health, logs the failure to `logs\update-paisa.log`,
  and exits non-zero.
- **Host isolation:** Uses `-p paisa` and explicit service names (`paisa-api`, `paisa-worker`,
  `paisa-web`). Never touches `cloudflared` or unrelated containers, never runs `docker * prune`,
  and never restarts Docker or WSL.

*Academic simulation; not financial advice.*
