# Deployment: Web UI systemd service

本文汇总各节点上 `codely-web-ui.service` 的 systemd 配置与验证方式。

---

## G1 head (codely-h20-05)

> 节点：`codely-h20-05`（public `14.103.197.243` / internal `10.0.0.39`）

### Service 概览

- Service name: `codely-web-ui.service`
- 状态：`enabled` + `active (running)`
- Unit file: `/etc/systemd/system/codely-web-ui.service`
- 运行用户：`root`
- WorkingDirectory: `/`
- Node/Codely PATH：`/root/.nvm/versions/node/v24.13.0/bin` (通过 systemd `Environment=PATH=...` 注入)

### 实际启动命令（ExecStart）

```bash
/root/.nvm/versions/node/v24.13.0/bin/codely serve web-ui -y --host 0.0.0.0 --debug
```

- `--host 0.0.0.0`：对外监听所有网卡
- `--debug`：开启 debug 日志

### 监听端口

从 `ss -tulpn` 观察到该服务监听：

- `0.0.0.0:3939`

### Unit file 内容（现网）

```ini
[Unit]
Description=Codely Web UI
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=root
Environment="PATH=/root/.nvm/versions/node/v24.13.0/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
WorkingDirectory=/
ExecStart=/root/.nvm/versions/node/v24.13.0/bin/codely serve web-ui -y --host 0.0.0.0 --debug
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
```

---

## Remote A (ssh -A -p 8091 root@101.89.57.74)

> hostname: `ecs-chengfenglin-5979`

### 现状与问题（探查结果）

- `codely-web-ui.service`：**最初不存在**（Unit not found）
- `codely`：安装在 NVM 下，但 **默认 PATH 不包含 NVM**
  - `/root/.nvm/versions/node/v25.0.0/bin/codely`
  - 需要在 systemd unit 的 `Environment=PATH=...` 显式注入 `/root/.nvm/versions/node/v25.0.0/bin`

### 已部署的 systemd service（已创建并启动）

- Unit file: `/etc/systemd/system/codely-web-ui.service`
- ExecStart:
  ```bash
  /root/.nvm/versions/node/v25.0.0/bin/codely serve web-ui -y --host 0.0.0.0 --debug
  ```
- 状态：`enabled` + `active (running)`
- 监听端口：`0.0.0.0:3939`
- 启动日志包含：`✅ Web UI listening on http://0.0.0.0:3939`

Unit file 内容：

```ini
[Unit]
Description=Codely Web UI
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=root
Environment="PATH=/root/.nvm/versions/node/v25.0.0/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
WorkingDirectory=/
ExecStart=/root/.nvm/versions/node/v25.0.0/bin/codely serve web-ui -y --host 0.0.0.0 --debug
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
```

---

## Remote B (ssh -A -p 8090 root@101.89.57.74)

> hostname: `ecs-chengfenglin-64b9`

### 现状与问题（探查结果）

- `codely-web-ui.service`：**最初不存在**（Unit not found）
- `codely`：安装在 NVM 下，但 **默认 PATH 不包含 NVM**
  - `/root/.nvm/versions/node/v25.0.0/bin/codely`

### 已部署的 systemd service（已创建并启动）

- Unit file: `/etc/systemd/system/codely-web-ui.service`
- ExecStart:
  ```bash
  /root/.nvm/versions/node/v25.0.0/bin/codely serve web-ui -y --host 0.0.0.0 --debug
  ```
- 状态：`enabled` + `active (running)`
- 监听端口：`0.0.0.0:3939`
- 启动日志包含：`✅ Web UI listening on http://0.0.0.0:3939`

Unit file 内容：

```ini
[Unit]
Description=Codely Web UI
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=root
Environment="PATH=/root/.nvm/versions/node/v25.0.0/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
WorkingDirectory=/
ExecStart=/root/.nvm/versions/node/v25.0.0/bin/codely serve web-ui -y --host 0.0.0.0 --debug
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
```

---

## 常用运维命令（通用）

```bash
# 状态
systemctl status codely-web-ui --no-pager -l

# 重启
systemctl restart codely-web-ui

# 开机自启
systemctl enable codely-web-ui

# 查看日志
journalctl -u codely-web-ui -n 200 --no-pager
journalctl -u codely-web-ui -f

# 查看监听端口
ss -tulpn | grep -E '(:3939\b|codely|node)'
```

## 修改配置（建议用 override）

如需改端口/关闭 debug/绑定内网 IP，建议使用 systemd override：

```bash
systemctl edit codely-web-ui
systemctl daemon-reload
systemctl restart codely-web-ui
```

示例（重写 ExecStart 必须先清空）：

```ini
[Service]
ExecStart=
ExecStart=/root/.nvm/versions/node/v25.0.0/bin/codely serve web-ui -y --host 0.0.0.0
```