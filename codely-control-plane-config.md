# Codely Control Plane Service Configuration

## Overview

The `codely-control-plane.service` is a systemd service that runs the Codely control plane server. It listens on all network interfaces on port 4040.

## Current Configuration

### Base Service File

**Location:** `/etc/systemd/system/codely-control-plane.service`

```ini
[Unit]
Description=Codely Control Plane
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=nemo
Environment="PATH=/home/nemo/.nvm/versions/node/v20.19.1/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
WorkingDirectory=/home/nemo
ExecStart=/home/nemo/.nvm/versions/node/v20.19.1/bin/codely serve control-plane --host 0.0.0.0 --port 4040
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
```

### Override Configuration

**Location:** `/etc/systemd/system/codely-control-plane.service.d/override.conf`

```ini
[Service]
ExecStart=
ExecStart=/home/nemo/.nvm/versions/node/v20.19.1/bin/codely serve control-plane --host 0.0.0.0 --port 4040 --debug
```

The override adds the `--debug` flag for verbose logging.

---

## Configuration Methods

### Method 1: Edit Base Service File (Not Recommended)

```bash
sudo nano /etc/systemd/system/codely-control-plane.service
sudo systemctl daemon-reload
sudo systemctl restart codely-control-plane
```

### Method 2: Use systemd Override (Recommended)

Overrides allow you to modify settings without touching the base file, making updates cleaner.

```bash
# Create override directory if needed
sudo mkdir -p /etc/systemd/system/codely-control-plane.service.d

# Edit or create override
sudo systemctl edit codely-control-plane
```

This opens an editor for `/etc/systemd/system/codely-control-plane.service.d/override.conf`.

---

## Common Configuration Changes

### Change Port

```ini
[Service]
ExecStart=
ExecStart=/home/nemo/.nvm/versions/node/v20.19.1/bin/codely serve control-plane --host 0.0.0.0 --port 8080
```

### Bind to Specific IP

```ini
[Service]
ExecStart=
ExecStart=/home/nemo/.nvm/versions/node/v20.19.1/bin/codely serve control-plane --host 127.0.0.1 --port 4040
```

### Disable Debug Mode

Remove or comment out the override:

```bash
sudo rm /etc/systemd/system/codely-control-plane.service.d/override.conf
sudo systemctl daemon-reload
sudo systemctl restart codely-control-plane
```

Or create an override without `--debug`:

```ini
[Service]
ExecStart=
ExecStart=/home/nemo/.nvm/versions/node/v20.19.1/bin/codely serve control-plane --host 0.0.0.0 --port 4040
```

### Add Environment Variables

```ini
[Service]
Environment="LOG_LEVEL=info"
Environment="NODE_ENV=production"
ExecStart=
ExecStart=/home/nemo/.nvm/versions/node/v20.19.1/bin/codely serve control-plane --host 0.0.0.0 --port 4040
```

### Change Restart Behavior

```ini
[Service]
Restart=on-failure
RestartSec=10
```

Options:
- `always` — Always restart on stop
- `on-failure` — Only restart on non-zero exit code
- `no` — Never restart automatically

---

## Service Management Commands

| Action | Command |
|--------|---------|
| Start | `sudo systemctl start codely-control-plane` |
| Stop | `sudo systemctl stop codely-control-plane` |
| Restart | `sudo systemctl restart codely-control-plane` |
| Status | `sudo systemctl status codely-control-plane` |
| View logs | `sudo journalctl -u codely-control-plane -f` |
| Enable on boot | `sudo systemctl enable codely-control-plane` |
| Disable on boot | `sudo systemctl disable codely-control-plane` |
| Reload systemd | `sudo systemctl daemon-reload` |

---

## Available CLI Flags

Check available options:

```bash
codely serve control-plane --help
```

Common flags:

| Flag | Description | Default |
|------|-------------|---------|
| `--host` | Bind address | `0.0.0.0` |
| `--port` | Listen port | `4040` |
| `--debug` | Enable debug logging | `false` |

---

## Troubleshooting

### Check Service Status

```bash
sudo systemctl status codely-control-plane
```

### View Recent Logs

```bash
sudo journalctl -u codely-control-plane -n 100
```

### Follow Logs in Real-time

```bash
sudo journalctl -u codely-control-plane -f
```

### Check if Port is in Use

```bash
sudo ss -tlnp | grep 4040
```

### Verify Node.js Path

```bash
which codely
# Should output: /home/nemo/.nvm/versions/node/v20.19.1/bin/codely
```

---

## Summary

| Setting | Current Value | File |
|---------|---------------|------|
| User | `nemo` | Base |
| WorkingDirectory | `/home/nemo` | Base |
| Host | `0.0.0.0` | Base + Override |
| Port | `4040` | Base + Override |
| Debug | Enabled | Override |
| Restart | `always` | Base |
| RestartSec | `3` | Base |
