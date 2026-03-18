# Deployment: vLLM GLM5 compose watchdog cron (Remote A/B)

目标：每天 **CST 08:00 (Asia/Shanghai)** 检查 `http://127.0.0.1:8000/v1/models`，如不健康则：
1) 若发现 GPU 上有 *非目标容器* 的 compute 进程，先杀掉（保留目标容器 `vllm-glm5`）
2) 执行 `docker compose -f /data/docker-compose.yaml up -d`
3) 等待 endpoint 恢复（最多 10 分钟）
4) 全过程 oplog 落盘到 `/data/oplog/`

适用机器：
- Remote A: `ssh -A -p 8091 root@101.89.57.74` (hostname: `ecs-chengfenglin-5979`)
- Remote B: `ssh -A -p 8090 root@101.89.57.74` (hostname: `ecs-chengfenglin-64b9`)

---

## 现网 compose

`/data/docker-compose.yaml`（两台一致）：
- service: `vllm-glm5`
- container_name: `vllm-glm5`
- `network_mode: host`
- 暴露：localhost `:8000`（OpenAI compat）

---

## Watchdog 脚本

路径：`/usr/local/bin/ensure-vllm-compose-up.sh`

关键点：
- **只在 endpoint 不健康时** 才执行 kill + `docker compose up -d`
- GPU 进程清理：
  - 使用 `nvidia-smi --query-compute-apps=pid` 获取 compute PIDs
  - 通过 `docker inspect` 获取目标容器 pid + container id 前缀
  - 若 PID 属于目标容器则跳过；否则先 `SIGTERM`，再 `SIGKILL`
- 等待 endpoint：最多 1200s（20min），每 5s 探测一次
- 日志：
  - `/data/oplog/ensure-vllm-compose-up.log`（脚本自写，带 CST 时间戳）
  - 额外 cron stdout/stderr：`/data/oplog/ensure-vllm-compose-up.cron.log`

---

## Cron 配置

路径：`/etc/cron.d/ensure-vllm-compose-up`

```cron
CRON_TZ=Asia/Shanghai
SHELL=/bin/bash
PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

0 8 * * * root /usr/local/bin/ensure-vllm-compose-up.sh >>/data/oplog/ensure-vllm-compose-up.cron.log 2>&1
```

> 注意：两台机器系统时区是 UTC，但使用 `CRON_TZ=Asia/Shanghai` 强制按 CST 8 点执行。

---

## 运维命令

```bash
# 手动跑一遍（建议）
/usr/local/bin/ensure-vllm-compose-up.sh

# 看脚本日志
tail -n 200 /data/oplog/ensure-vllm-compose-up.log

# 看 cron 运行输出
tail -n 200 /data/oplog/ensure-vllm-compose-up.cron.log

# 看服务是否起来
docker compose -f /data/docker-compose.yaml ps
curl -fsS http://127.0.0.1:8000/v1/models | head
```
