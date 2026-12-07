# Paper-Agent 课堂部署与演示

## 选择入口

| 场景 | 地址 | 现场依赖 |
|---|---|---|
| 从其他设备使用已部署的工作台 | [公网登录](https://43.142.246.252/login) | 由管理员创建的独立账号 |
| 从其他设备观看固定案例 | [公网 RDMA 回放](https://43.142.246.252/sessions?walk=rdma) · [公网 FewRel 回放](https://43.142.246.252/sessions?walk=fewrel) | 浏览器 |
| 在项目机投屏，展示真实检索到阅读的流程 | [会话工作台](http://127.0.0.1:8786/sessions)左侧历史 | 已启动本机服务，并有完成的会话 |
| 换电脑或断网，回放同一批候选的排名与引文图 | [RDMA 快照](http://127.0.0.1:8786/sessions?walk=rdma) | 本机已提前安装 Paper-Agent |
| 改用少样本关系分类案例 | [FewRel 快照](http://127.0.0.1:8786/sessions?walk=fewrel) | 本机已提前安装 Paper-Agent |
| 现场输入新问题，走一遍完整调研 | [会话工作台](http://127.0.0.1:8786/sessions) | 可访问论文源和已配置的模型服务 |

表中 8786 是启动默认值。指定其他端口时按终端打印的地址访问。已完成的在线会话保存在运行它的设备，RDMA 快照含论文题名、排名、概率和引文边。

## 在展示电脑提前准备

1. 克隆项目或将课程提交 ZIP 解压到可写目录。准备 Python 3.12、uv、Node.js 22 和 npm。
2. 在项目根目录联网执行 `python workbench.py setup`。脚本校验固定版上游源码，在该目录构建后端虚拟环境与 Vue 前端。
3. 执行 `python workbench.py serve`。Windows 也可在 PowerShell 执行 `.\Start-Demo.ps1`。终端会打印 RDMA 和 FewRel 两个入口。使用 `--port 8787` 或 `-Port 8787` 可指定端口。
4. 打开 RDMA 快照，确认默认看到五篇，第三篇右侧是「原第 17 名」。点开论文，确认显示 17、16、3，再打开引文图试一次单步。随后可断开互联网，刷新同一地址确认回放。

## 投屏顺序

1. 在原工作台展示已完成的 RDMA 会话或打开快照。指出「论文检索」留下 21 篇，新增的「先读清单」选了 5 篇。
2. 点第三篇。沿着「原序 17 → 结合文本 16 → 加入引用 3」讲清楚文本和图各改变了什么。
3. 打开引文图，在「读者路径」点一两次「单步」，再切换到「访问概率」。用 PPT 的实验页说明 26 个测试查询中来源与文本融合平均得分最高。
4. 换机或检索服务临时不可用时，直接用本机 RDMA 快照。服务临时无法启动时，打开随包的 `演示截图`。课堂定稿中的模型、案例名次和部分界面来自更早的运行，现场展示以这次 RDMA 回放为准。

## 本机服务与分享

现场以投屏为主。本机服务绑定 `127.0.0.1`，可以把完整提交包交给老师在自己的电脑上安装复现。若需要同学异地在线试用，需要单独配置有访问控制的服务，模型凭据由服务端保管。课堂提交包只带冻结数据和公开论文元数据。

当链接打不开时，先检查服务终端打印的端口。若提示端口已被占用，另指定一个端口。工作台页面可打开但快照地址返回旧界面时，从当前解压目录重新运行 `python workbench.py setup`，再启动该目录的服务。

## 与已有项目共用 4 核 4 GB Linux

先用单进程回放模式验收。已保存的 RDMA 和 FewRel 图由工作台直接读取，适合课堂展示。若要现场跑完整调研，让 DeepSeek API 在远端处理模型调用，服务器承担检索、下载、解析和存档。一次先跑一个会话，将选读篇数设为 5。实际并发取决于服务器上现有服务的峰值占用。

登录服务器后先检查系统和监听端口：

```bash
cat /etc/os-release
free -h
df -h "$HOME"
ss -ltn
stat -fc %T /sys/fs/cgroup
```

内存看 `available`，并在已有项目忙时复测。若机器处于持续换页或没有空间留给新服务，先用项目机本地投屏。下面的服务示例以 **768 MiB 内存软限制、1 GiB 硬限制和 1 个 CPU 的时间配额**作为试运行预算。设置来自服务配置，现场完整调研仍须走一轮压力验证。用 `systemctl --user status paper-agent.service` 查看状态和资源占用。内存限制适用于 cgroup v2，最后一条命令应显示 `cgroup2fs`。[systemd 资源控制](https://www.freedesktop.org/software/systemd/man/latest/systemd.resource-control.html)

本机 Ubuntu 24.04（WSL2）已完成独立安装。按上述限额启动后，两种快照均通过浏览器回放，测试期间服务组内存峰值约 **142 MiB**。该数值来自本次快照回放，目标服务器应复核现有项目峰值和全文解析的资源需求。

需要试跑完整调研时，可以在安装后的上游工作树中修改 `config/system.yaml`，把 `concurrency.paper_task`、`concurrency.download` 和 `concurrency.read_model` 各设为 1，再在受保护的模型设置页配置 DeepSeek。先运行一次 5 篇任务，观察服务内存和用时。若还需限制下载大小，可调低 `read.max_file_size_mb`，超出限制的 PDF 会跳过全文下载。

将提交包解压到有权限的部署账号的 `~/apps/paper-rank`。用该账号准备 Python 3.12、uv、Node.js 22 与 npm。首次安装会创建专用虚拟环境，构建阶段另计资源，安排在现有服务的低峰时段。

```bash
cd ~/apps/paper-rank
python3 workbench.py setup
install -D -m 644 deployment/paper-agent.service ~/.config/systemd/user/paper-agent.service
systemctl --user daemon-reload
systemctl --user start paper-agent.service
curl -fsS http://127.0.0.1:8786/course-evaluation/results/walk/rdma.json >/dev/null
```

如果 8786 已占用，安装服务文件之前把 `ExecStart` 最后的端口换成空闲端口。通过验收后用 `systemctl --user enable paper-agent.service` 设为账号服务。若需要退出 SSH 后长期运行，检查该账号是否已启用 lingering，按服务器管理员的管理方式设置。临时停用只需 `systemctl --user stop paper-agent.service`。

从自己的电脑建立 **SSH 隧道**，然后打开 [服务器 RDMA 回放](http://127.0.0.1:18786/sessions?walk=rdma)：

```bash
ssh -N -L 127.0.0.1:18786:127.0.0.1:8786 账号@服务器
```

服务绑定服务器回环地址，隧道复用已有 SSH。需要从公网直接打开时，先启用下方的独立账号，再用 HTTPS 反向代理接入。工作台使用根路径的 `/api` 和 `/assets`，可为它分配独立子域。代理在线执行流时关闭响应缓冲。[Nginx 反向代理](https://nginx.org/en/docs/http/ngx_http_proxy_module.html)

## 启用独立账号

部署版可以启用账号模式。首个管理员沿用现有会话的所有者标识，原有会话和产物会出现在该管理员的工作台。普通账号只可访问自己的会话、产物和在线调研。管理员可以在「账号」页创建成员，成员在同一页面修改自己的密码。内置 RDMA 与 FewRel 快照仍可匿名回放。

先在安装后的上游工作树创建管理员。命令会提示输入并确认密码：

```bash
cd ~/apps/paper-rank/work/upstream/Paper-Agent-b0a04dda21d2c45218518512eaba8395852520ef
.venv/bin/python -m src.services.paper_rank_accounts create-admin admin
```

然后运行 `systemctl --user edit paper-agent.service`，为服务加入以下配置，并用 `systemctl --user restart paper-agent.service` 应用。通过现有 SSH 隧道打开工作台，在登录页使用刚创建的管理员账号。

```ini
[Service]
Environment=PAPER_RANK_ACCOUNTS=1
```

公网访问使用 HTTPS 反向代理转发到服务器的 `127.0.0.1:8786`。代理需保留浏览器使用的 Host，并向后端传递可信的 `X-Forwarded-Proto`。配置好 HTTPS 后，在服务环境中加入 `PAPER_RANK_SECURE_COOKIE=1` 并重启，使浏览器仅通过 HTTPS 发送登录 Cookie。代理需保留 SSE 流式传输。浏览器对 API 的写入请求由服务校验同源。登录状态和账号密码摘要保存在独立的 `data/paper_rank_accounts.sqlite3`，和会话数据库一起备份。[Nginx 转发与响应缓冲选项](https://nginx.org/en/docs/http/ngx_http_proxy_module.html) · [同源校验说明](https://cheatsheetseries.owasp.org/cheatsheets/Cross-Site_Request_Forgery_Prevention_Cheat_Sheet.html#using-standard-headers-to-verify-origin)

## 公网 IP 的 HTTPS 入口

在线实例的 Caddy 在 TCP 443 接收 HTTPS 请求，并转发到 Paper Rank 的回环端口。TCP 80 用于证书签发和续签所需的 HTTP-01 验证，以及跳转到 HTTPS。复用这个配置时，把两处 IP 换成目标服务器的公网 IPv4，并在云安全组允许这两个端口。Caddy 管理 IP 短周期证书的自动续期。[Caddy ACME 配置](https://caddyserver.com/docs/caddyfile/directives/tls#acme) · [Let’s Encrypt IP 地址证书](https://letsencrypt.org/2026/01/15/6day-and-ip-general-availability)

```caddyfile
{
    admin off
    default_sni 43.142.246.252
}

43.142.246.252 {
    tls {
        issuer acme https://acme-v02.api.letsencrypt.org/directory {
            profile shortlived
            disable_tlsalpn_challenge
        }
    }
    reverse_proxy 127.0.0.1:8786
}
```

从另一台机器打开 [登录页](https://43.142.246.252/login) 和 [RDMA 回放](https://43.142.246.252/sessions?walk=rdma) 验收。未登录时，请求会话和模型设置接口均应得到 HTTP 401。

```bash
curl -fsS https://43.142.246.252/api/access
curl -sS -o /dev/null -w '%{http_code}\n' https://43.142.246.252/api/sessions
curl -sS -o /dev/null -w '%{http_code}\n' https://43.142.246.252/api/settings
```
