# Deploying OrderFlow Lab

OrderFlow Lab is a plain Streamlit app: `app.py` + the `oflow/` package +
`requirements.txt`. Anything that can run a Python container or Streamlit app
can host it. Pick one of the options below.

> **Privacy / access first:** the app has **no login screen**. Anyone who can
> reach the URL can use it and upload data. Streamlit Community Cloud apps are
> public by default. For private data use a private VM / VPN / access proxy,
> or a private Space. Uploaded CSVs are only held in server memory for the
> browser session and are not written to disk by the app.

---

## Option A — Streamlit Community Cloud (free, easiest)

Good for a demo or portfolio piece. No server management; the app sleeps after
inactivity and wakes on the next visit.

1. **Put the project on GitHub.** Create a repository and push the *contents*
   of this folder (`app.py` must be at the repo root):
   - With Git installed:
     ```bash
     cd orderflow_lab
     git init
     git add .
     git commit -m "OrderFlow Lab"
     git branch -M main
     git remote add origin https://github.com/<you>/orderflow-lab.git
     git push -u origin main
     ```
   - Without Git: on github.com create a repo, choose **Add file → Upload
     files**, drag in `app.py`, `requirements.txt`, `README.md`, `oflow/`,
     `.streamlit/`, `examples/` (everything except `server.log`, `tests/` and
     `__pycache__` are optional).
2. Go to <https://share.streamlit.io> → **Create app** → **Deploy a public
   app from GitHub**.
3. Repository `<you>/orderflow-lab`, branch `main`, main file path `app.py`.
4. Click **Deploy**. First build takes a few minutes while it installs
   `requirements.txt`. You get a URL like
   `https://orderflow-lab.streamlit.app`.

Notes:

- Free apps run in a shared, memory-limited container (~1 GB). The built-in
  synthetic generator (80k ticks) is comfortable; very large real tick CSVs
  (hundreds of MB) may exceed memory. Tick-bar/volume-bar modes with too small
  a threshold can also create tens of thousands of bars — keep bar sizes sane.
- Free apps **sleep** when idle and cold-start in ~30–60 s; that is normal.
- Session state (uploads, settings) is lost when the app sleeps or restarts.
  Use the in-app **CSV / HTML report downloads** to keep results.
- Never commit secrets; `.gitignore` already excludes `server.log` and
  `.streamlit/secrets.toml`.

---

## Option B — Docker (any VM, Render, Railway, Fly.io, ...)

A `Dockerfile` and `.dockerignore` are included. The container listens on
`$PORT` (default `8501`) and binds `0.0.0.0`, and has a health check on
`/_stcore/health`.

### Locally

```bash
docker build -t orderflow-lab .
docker run --rm -p 8501:8501 orderflow-lab
# open http://127.0.0.1:8501
```

### A small cloud VM (DigitalOcean, Hetzner, AWS Lightsail, Azure, ...)

```bash
# on the VM (Ubuntu example)
sudo apt-get update && sudo apt-get install -y docker.io
git clone https://github.com/<you>/orderflow-lab.git
cd orderflow-lab
docker build -t orderflow-lab .
docker run -d --name orderflow --restart unless-stopped -p 127.0.0.1:8501:8501 orderflow-lab
```

Then put a TLS-terminating reverse proxy in front of it. Example `Caddyfile`
(automatic HTTPS + basic auth):

```
orders.example.com {
    basic_auth {
        analyst $2a$14$REPLACE_WITH_CADDY_HASHED_PASSWORD
    }
    reverse_proxy 127.0.0.1:8501
}
```

Generate the hash with `caddy hash-password`. Open port 443 in the cloud
firewall and **do not** expose 8501 directly. The VM must stay powered on for
the app to stay reachable; a small always-on instance is typically a few
dollars per month.

### Platform-as-a-Service

- **Render / Railway / Fly.io**: create a new web service from the GitHub repo,
  choose the **Docker** runtime (the Dockerfile is detected). The platform
  injects `$PORT`; the container already honours it. Health check path:
  `/_stcore/health`. Free tiers sleep on inactivity and have limited RAM.
- **Hugging Face Spaces**: create a Space with SDK **Docker** (or Streamlit),
  upload the same files, set the app port to `8501` (Docker) — or for the
  Streamlit SDK upload `app.py`, `requirements.txt`, `oflow/`,
  `.streamlit/` and add the usual `sdk: streamlit` / `app_file: app.py`
  metadata block at the top of `README.md`.

> The Dockerfile was written for standard Streamlit images but was **not built
> in this environment** (Docker is not installed on this Windows machine).
> Building it locally with the command above is the quickest way to confirm
> your Docker setup.

---

## Option C — This Windows PC, always ready while it is on

Already configured on this machine:

- A Windows Task Scheduler task named **OrderFlow Lab** starts
  `pythonw -m streamlit run app.py` hidden at your logon (20 s delay), bound
  to `127.0.0.1:8501` (local only — not reachable from other machines).
- Check it:
  ```powershell
  schtasks /Query /TN "OrderFlow Lab" /V /FO LIST
  curl.exe http://127.0.0.1:8501/_stcore/health      # -> ok
  ```
- Run it right now without logging off: `schtasks /Run /TN "OrderFlow Lab"`
  (or just double-click `run.bat`, which opens the browser and starts the
  server only if it is not already up).
- Stop the server: double-click `stop.bat`.
- Remove auto-start: `schtasks /Delete /TN "OrderFlow Lab" /F`.
- Re-create auto-start:
  ```powershell
  $proj = "C:\Users\Dell\OneDrive\Documents\Default Project\orderflow_lab"
  $pyw  = "C:\Users\Dell\AppData\Local\Microsoft\WindowsApps\pythonw.exe"
  $user = "$env:USERDOMAIN\$env:USERNAME"
  $a = New-ScheduledTaskAction -Execute $pyw -Argument "-m streamlit run app.py --server.headless=true --server.address=127.0.0.1 --server.port=8501" -WorkingDirectory $proj
  $t = New-ScheduledTaskTrigger -AtLogOn -User $user; $t.Delay = "PT20S"
  $s = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1) -MultipleInstances IgnoreNew -Hidden
  Register-ScheduledTask -TaskName "OrderFlow Lab" -Action $a -Trigger $t -Settings $s -Principal (New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited) -Force
  ```

This survives reboots/logons only while the PC is on; it cannot serve while
the machine is shut down. For 24/7 availability use Option A or B.

> If you use the Windows Python Store install in this project, note that the
> scheduled task relies on the `pythonw.exe` app-execution alias in
> `%LOCALAPPDATA%\Microsoft\WindowsApps`, which exists per user. If Python is
> ever reinstalled elsewhere, update the task's program path (or re-run the
> command above with the new path).

---

## Which option should I pick?

| Need | Use |
|---|---|
| Share a demo link, free, no maintenance | **A — Streamlit Community Cloud** |
| Always on, private, own domain, login | **B — Docker on a small VM** |
| Only use on this PC | **C — already configured** |

Whatever you choose, keep the disclaimer in mind: results on synthetic data
are demonstration only; verify with real data and independent analysis.
