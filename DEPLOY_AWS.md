# Put Vision Bridge on AWS

## 1. Pick the server

| Use | EC2 type | Rough cost |
|---|---|---|
| Try it / dashboard only (slow analysis) | `t3.medium` (2 CPU, 4 GB) | ~$1 a day |
| Dashboard + fast video analysis | `g4dn.xlarge` (NVIDIA T4 GPU) | ~$0.55–0.75 an hour - **stop it when not in use** |

- Region: **Asia Pacific (Mumbai) ap-south-1**
- `t3.micro` (free tier) is too small - PyTorch needs more than 1 GB memory
- GPU servers: first ask AWS for permission - *Service Quotas > EC2 > "Running On-Demand G and VT instances"* > request **4**
- Set a budget alarm: *Billing > Budgets > Create budget* (e.g. $20)

## 2. Launch it (AWS Console > EC2 > Launch instance)

- Name: `vision-bridge`
- Image:
  - t3.medium: **Ubuntu Server 24.04**
  - g4dn.xlarge: **Deep Learning OSS Nvidia Driver AMI GPU PyTorch (Ubuntu)** - GPU drivers included
- Key pair: create one, download the `.pem` file (e.g. to `Downloads`)
- Network > Security group - allow:
  - SSH, port 22, **My IP**
  - Custom TCP, port **8501**, My IP (or Anywhere to share with a client)
- Storage: **40 GB**
- Launch, then copy the **Public IPv4 address**

## 3. Connect from PowerShell

```powershell
cd $HOME\Downloads
ssh -i vision-bridge.pem ubuntu@YOUR-SERVER-IP
```

(If it says the key is "too open": right-click the .pem > Properties > Security > Advanced > Disable inheritance > keep only your user.)

## 4. Install (on the server)

```bash
git clone https://github.com/Reniya-00/VISION-BRIDGE.git
cd VISION-BRIDGE
git checkout claude/crowd-heatmap      # skip once this branch is merged into main
bash deploy/aws_setup.sh
```

Takes ~10 minutes. At the end it prints the address: open **http://YOUR-SERVER-IP:8501**.
The app now starts by itself, also after a restart.

## 5. Copy your data (optional, from PowerShell on your laptop)

Employees you registered on your laptop live in `database\visionbridge.db`:

```powershell
scp -i $HOME\Downloads\vision-bridge.pem "C:\Users\reniy\OneDrive\Desktop\Vision bridge\database\visionbridge.db" ubuntu@YOUR-SERVER-IP:VISION-BRIDGE/database/
```

## 6. Everyday commands (on the server)

| Do | Command |
|---|---|
| See if it's running | `sudo systemctl status visionbridge` |
| See errors | `journalctl -u visionbridge -n 50` |
| Restart | `sudo systemctl restart visionbridge` |
| Get new code | `cd ~/VISION-BRIDGE && git pull && sudo systemctl restart visionbridge` |

Stop the server when not using it: *EC2 > Instances > Instance state > Stop* (no compute cost while stopped; storage still ~$3/month).

## Good to know

- **Live Attendance (webcam) needs HTTPS** - browsers block the camera on `http://IP`. For that, add a domain name + free HTTPS certificate (nginx + Let's Encrypt). Uploads and heatmaps work fine over http.
- No login yet - anyone with the address can open it. Keep port 8501 limited to **My IP** until login is added.
- Upload limit is set to 2 GB per video (`.streamlit/config.toml`).
