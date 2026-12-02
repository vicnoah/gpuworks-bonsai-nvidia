# Ternary-Bonsai-2.5-27B-GGUF 在 GPUWorks 上的 NVIDIA 部署

[![Build and push GHCR image](https://github.com/vicnoah/gpuworks-bonsai-nvidia/actions/workflows/build-push.yml/badge.svg)](https://github.com/vicnoah/gpuworks-bonsai-nvidia/actions/workflows/build-push.yml)

只保留 CUDA/NVIDIA 路径；Mac/Metal 不在此方案内。结论：GPUWorks 内置引擎是 vLLM/SGLang，没有 CUDA 版 llama.cpp 镜像，因此必须走「自建 PrismML fork 镜像 + `callable` 引擎 + 模板手工命令」。

## 关键事实

| 项 | 值 |
|---|---|
| 模型 | `prism-ml/Ternary-Bonsai-2.5-27B-GGUF` |
| 固定 revision | `7d514b3e5efec2964456e23ddf012cc209b71ca8` |
| 权重文件 | `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf`（6,232,818,944 字节 ≈ 5.8 GiB） |
| 运行时 | PrismML llama.cpp fork，锁定 `prism-b12220-41c86f7`；CUDA 12.8 包用于 Blackwell，旧卡用 12.4 包 |
| 加速 | 内置 MTP 草稿头：`--spec-type draft-mtp --spec-draft-n-min 0 --spec-draft-n-max 3 --spec-draft-p-min 0.1`，NVIDIA 解码约 1.5–1.8× |
| 采样 | `--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0`，模型默认 xhigh 推理 |
| 上下文 | 模型上限 262144；本模板两档：8–12 GB 用 16384，12 GB+ 用 32768 |

**最重要的坑**：注册模型时必须用 `subfolder` 只锁这一个 GGUF。整仓约 49 GB，若整仓注册，调度器会按 49 GB 估算权重，任何单卡都会判为放不下。

## 为什么不会下载 49 GB，以及如何确认

GPUWorks 模板规范对 `subfolder` 的定义是：优先按目录前缀选子树；**当该名字不是目录而是仓库里的一个文件时，只下载这一个文件**。本模板填的是文件名 `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf`，所以下载量是 **6,232,818,944 字节（约 5.8 GiB）**，不是整仓。

但有一个前提：**部署时必须让平台按模板声明的 source 注册模型，不要选用之前手动注册过的“整仓模型”**。GPUWorks 的模板权重查询会把整仓模型也列为可选项，因为整仓能覆盖单文件请求。

部署前按这 4 点核对：

1. 模板里 `weights.sources[].modelscope.subfolder` 是完整文件名，不是目录、不是空值。
2. 部署页的 **Weight source** 显示带该文件名，或模型详情的 size 约 `6.23 GB / 5.8 GiB`。
3. 如果 Models 里已经有一条不带子目录的整仓记录，先删除或至少不要选它。
4. 下载完成后在节点上看模型目录：`du -sh <model_path>` 应约 5.8G；若接近 49G，说明选错了整仓模型，删除该副本重新按模板部署。

精简掉的文件包括另外 5 个主 GGUF 和 2 个 mmproj 视觉投影，总下载量差约 43 GB。

## 文件说明

- `Dockerfile`：基于 `nvidia/cuda` 运行时，解压 PrismML fork 的 CUDA 预编译包。
- `start-bonsai.sh`：容器内的 `llama-server` 启动脚本，读取 GPUWorks 注入的端口、模型路径和对外模型名。
- `inference-template.yaml`：GPUWorks 推理模板，含两档 GPU 规格、单文件权重源、`openai.chat` 声明和手工命令。
- 本文件：操作步骤与验收方法。

## 部署步骤

### 1. 准备 GPUWorks 与节点

```bash
bash <(curl -fsSL https://dl.gpuworks.ai/get.sh) --quiet
```

控制台默认 `http://<server>:8800`。在 Web UI 的 **Compute nodes → Add node** 生成接入命令，在已装 NVIDIA 驱动和 NVIDIA Container Toolkit 的 GPU 机器上执行；agent 通过 WebSocket 反向连接，节点不需要开放入站端口。

### 2. 镜像（已推送到 GHCR）

已在 WSL 中构建并推送完成：

```text
ghcr.io/vicnoah/gpuworks-bonsai-nvidia:prism-b12220-cuda12.8
大小: 约 2.61 GB（镜像层），bin: llama-server build 12220 / commit 41c86f7d6

> digest 会随每次 Actions 构建更新；以 GHCR 页面或 `docker buildx imagetools inspect ghcr.io/vicnoah/gpuworks-bonsai-nvidia:prism-b12220-cuda12.8` 输出为准。
```

仓库和 GHCR 包均为 **public**，GPUWorks 节点可免密拉取。

**自动构建**：`.github/workflows/build-push.yml` 在 push 到 `main`、打 `v*` tag 或手动 `workflow_dispatch` 时，自动构建并推送到 GHCR。默认 CUDA 12.8；手动触发时可选 CUDA 12.4。Actions 会生成 `prism-b12220-cuda12.8`、`latest` 和 commit SHA 标签。

首次推送前，需要在 GHCR 包设置页 **Manage Actions access → Add Repository** 关联 `vicnoah/gpuworks-bonsai-nvidia`，并把角色设为 **Write**；否则 `GITHUB_TOKEN` 会报 `permission_denied: write_package`。当前已完成该关联，工作流已跑通。

> 注：GitHub 没有提供修改包可见性的 REST API，包可见性只能在 GitHub 网页的包设置中调整。

WSL 侧重新登录（token 需 `write:packages`）：

```bash
gh auth refresh -h github.com -s write:packages
gh auth token | docker login ghcr.io -u vicnoah --password-stdin
```

如需重建（默认 CUDA 12.8，Blackwell 需要）：

```bash
cd gpuworks-bonsai-nvidia
docker build \
  --build-arg CUDA_BASE=12.8.1-runtime-ubuntu22.04 \
  --build-arg CUDA_ASSET=12.8 \
  -t ghcr.io/vicnoah/gpuworks-bonsai-nvidia:prism-b12220-cuda12.8 .
docker push ghcr.io/vicnoah/gpuworks-bonsai-nvidia:prism-b12220-cuda12.8
```

旧驱动或 Turing/Ampere 可改 12.4，并同步修改 YAML 里的 `image`：

```bash
docker build \
  --build-arg CUDA_BASE=12.4.1-runtime-ubuntu22.04 \
  --build-arg CUDA_ASSET=12.4 \
  -t ghcr.io/vicnoah/gpuworks-bonsai-nvidia:prism-b12220-cuda12.4 .
docker push ghcr.io/vicnoah/gpuworks-bonsai-nvidia:prism-b12220-cuda12.4
```

没有 registry 时，可 `docker save` 成归档后通过 GPUWorks 的 HTTP 镜像导入方式提供。

### 3. 在 GPUWorks 注册镜像

**Images → Custom → Add image**，引擎选 `callable`，framework 填 `cuda`，镜像引用填：

```text
ghcr.io/vicnoah/gpuworks-bonsai-nvidia:prism-b12220-cuda12.8
```

不要用 `latest` 这类滚动 tag。`callable` 引擎不生成命令行，完整命令来自模板；自定义镜像按 engine 字段在部署页可见。若包保持 private，需给 GPUWorks 节点配置 GHCR pull secret，或先按第 2 步改成 public。

### 4. 导入模板并部署

1. 确认 `inference-template.yaml` 中的 `image` 为 `ghcr.io/vicnoah/gpuworks-bonsai-nvidia:prism-b12220-cuda12.8`（已填好）。
2. **Inference Templates → Import Templates** 导入。
3. 从该模板点 Deploy。模板已声明 weight source 的 `repo_id` / `revision` / `subfolder`，部署表单会据此注册**单文件**模型；不要另外手动注册整个仓库。
4. 按显卡选择规格：8–12 GB 选 `bonsai25-27b-ptq1-mtp-cuda-8g`，12 GB+ 选 `bonsai25-27b-ptq1-mtp-cuda-16g`。
5. Public Model Name 设为 `bonsai`（或任意短名），单节点、1 张 NVIDIA GPU。
6. 等待实例状态 Running 且健康检查 Healthy。

手工命令会注入这些平台变量并交给 `/usr/local/bin/start-bonsai.sh`：

```sh
GPUWORKS_MODEL_PATH          # 单文件权重挂载路径
GPUWORKS_API_HOST            # callable 引擎为 0.0.0.0
GPUWORKS_API_PORT            # 平台分配，网关和健康检查使用
GPUWORKS_SERVED_MODEL_NAME   # 对外模型名，传给 --alias，避免 404
BONSAI_CTX                   # 16384 或 32768
```

### 5. 验证

```bash
curl http://<server>:8800/v1/chat/completions \
  -H "Authorization: Bearer <GPUWorks API Token>" \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "bonsai",
    "messages": [{"role": "user", "content": "用一句话解释三值量化"}],
    "max_tokens": 16384,
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0
  }'
```

- `max_tokens` 太小会只看到思考过程、看不到答案；模型默认 xhigh 推理强度。
- 确认 MTP 生效：响应 `timings.draft_n > 0`。若为 0，检查权重是否是 `-mtp.gguf`、二进制是否为 PrismML fork。
- 跑通后可用 **More → Save as template** 固化，或把模板贡献给 GPUWorks catalog。

## 常见问题

| 现象 | 原因与处理 |
|---|---|
| 部署被判 `DEPLOYMENT_NEVER_FITS` / 节点不可选 | 权重被按整仓 49 GB 估算。确认模板 source 的 `subfolder` 是单个 GGUF 文件名；显存准入由 `placement` 的 `gpu_memory_mib_per_device` 决定，改模板 `weight_bytes` 无效。 |
| 启动报未知张量类型 / 输出乱码 | 二进制不匹配。PTQ1_0 必须用 PrismML fork；不要用 stock llama.cpp，也不要用旧版 fork 读 legacy `Q2_0`。 |
| 网关请求返回 404 model not found | `--alias` 没设成对外模型名。确认手工命令导出了 `GPUWORKS_SERVED_MODEL_NAME`，脚本用它设置 `--alias`。 |
| 显存不足 / OOM | 确认 `-np 1` 存在（自动模式默认可能开 4 slots）；把 `BONSAI_CTX` 降到 8192 或 16384；8–12 GB 卡不要强行 32K。 |
| 导入模板提示 callable 未声明 metrics | 只是告警。llama.cpp 的 `/metrics` 指标名不属于 vLLM/SGLang 前缀，平台不会自动映射；不影响服务。 |
| 需要图像输入 | 另加 `mmproj-Q8_0.gguf` 作为第二权重组件；脚本会自动检测同目录下的 `*mmproj*.gguf` 并加 `--mmproj`。纯文本场景无需下载。 |

## 资料来源

ModelScope 模型文件 API 与 README、PrismML Bonsai-demo（README / MODEL-FORMATS / SPECULATIVE / download_binaries.sh）、PrismML llama.cpp fork release 资产、GPUWorks docs-en（deploy-models、launch-config、image-families、inference-catalog-spec、download-and-sync-models、api）。
