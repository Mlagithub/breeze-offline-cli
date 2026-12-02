# Breeze 有声剧离线安装包

目标机：Ubuntu 22.04 + A100/A800，完全断网。已具备：Python 3.10、ffmpeg、Node 24.14.0、Docker 20.10.25。
用途（自用/非商业）：breeze-tts 出声 → breeze-adapter 适配 → shengchang 工作台成剧 → 文本拆解用内网 DeepSeek-4.1-flash。

> 许可提醒：Breeze TTS 2 权重仅限研究和非商业用途（自用 OK，对外销售/平台分发不行）。

## 包结构

```
breeze-offline/
├── 01_pylibs/app/          Python 依赖预装目录（linux x86_64 + cp310），目标机不需要 pip
├── 02_models/breeze-tts-2/ Breeze TTS 2 权重（~7 GB）
├── 03_shengchang/          shengchang-ai-studio 代码 + node_modules + 前端构建产物
├── 04_docker/              breeze-tts:a100-sm80 镜像（FLASH_ATTN_CUDA_ARCHS=80 构建）
├── 05_debs/                nvidia-container-toolkit 等 deb（构建机尽力下载，缺了见排错）
├── 06_app/                 adapter/（声场↔官方breeze 适配层）、stress/（压测）
├── target_install.sh       目标机安装（本文第 3 步）
├── target_service.sh       服务管理 start|stop|restart|status|smoke|logs
├── sha256sums.txt          传输完整性校验
└── README.md               本文件
```

## 1. 构建机（联网 Linux x86_64，WSL2 可，无需 GPU）

需要：docker、python3.10、node ≥22（建议 24，与目标机同主版本）、git、可选 hf CLI 与 apt。

```bash
cd offline/
./build_bundle.sh                       # 全量：镜像+依赖+shengchang+权重+deb
./build_bundle.sh --skip-weights        # 权重已单独拷过时
./build_bundle.sh --with-native-tts     # 额外带一份原生 Python 版 breeze-tts（flash-attn 等装不进 wheel 的会记入 native_missing.txt）
```

产物 `dist/breeze-offline-bundle.tar.gz`（约 15~25 GB）。权重许可要求自行下载，构建脚本已代下；
若你在不能下载权重的机器上构建，用 `--skip-weights` 后在别的机器执行：
`hf download BreezeBlue/breeze-tts-2 --local-dir 02_models/breeze-tts-2`

## 2. 传输与校验

拷贝 tar.gz 到目标机（移动硬盘/内网 scp 均可），然后：

```bash
tar -xzf breeze-offline-bundle.tar.gz
cd breeze-offline && sha256sum -c sha256sums.txt    # 安装脚本也会再校验一次
```

## 3. 目标机安装（一次性）

```bash
./target_install.sh          # 默认装到 ~/breeze，BREEZE_HOME=/opt/breeze 可改
```

脚本会：预检（docker/node/python3.10/ffmpeg/nvidia-smi）→ 装 deb → 配 docker nvidia runtime →
部署文件 → docker load 镜像 → 冒烟测试。

## 4. 启动与验证

```bash
./target_service.sh start      # breeze-tts(7860) + adapter(4180) + shengchang(4173/4174)
./target_service.sh smoke      # 三个服务健康检查
./target_service.sh status / logs
```

首次冒烟 breeze 模型加载要 1~3 分钟。都 PASS 后打开声场界面，进「设置」：

1. **语音引擎**：选「本机 Breeze」，地址 `http://127.0.0.1:4180`。地址定了以后不要再改——它进配音缓存键，改了整本项目要重配。
2. **文本模型**：填内网 DeepSeek-4.1-flash 的 OpenAI 兼容 Base URL / Key / 模型名，点「测试连接」。要求输出上限 ≥16k token（小说拆解的 JSON 很大）。
3. **角色音色**：每个角色上传 10~30 秒参考录音克隆（5~10 秒可用但提示不稳定），或用音色设计生成后锁定。

## 5. 压测（上量前必做）

```bash
cd ~/breeze/app/stress
PYTHONPATH=~/breeze/pylibs/app python3 stress_test.py \
    --script sample_lines.jsonl --out results/base
# 换真实小说台词后：
PYTHONPATH=~/breeze/pylibs/app python3 stress_test.py \
    --script ch1.txt --repeat 2 --asr-model /path/faster-whisper-large-v3
```

看 `summary.json`：`overall_rtf`/`audio_minutes_per_wall_hour`（产能）、`flags`（漏读/截断嫌疑）、
`speakers[].similarity_min`/`f0_std_semitones`（音色漂移，<0.85 或 >3 半音要注意）、`asr.cer_p50`（字错率）。

## 6. 排错

1. **GPU 容器起不来**（`could not select device driver ""`）：目标机缺 nvidia-container-toolkit。
   离线装法：在联网 Ubuntu 22.04 上执行
   `apt-get download nvidia-container-toolkit nvidia-container-toolkit-base libnvidia-container-tools libnvidia-container1`
   （需先按 NVIDIA 官方文档配置 apt 源），把 deb 放进 `05_debs/` 重跑 `target_install.sh`。
2. **`docker load` 报 OCI 不兼容**：docker 20.10 太老。在构建机用 `DOCKER_BUILDKIT=0` 重构建一次再 save。
3. **驱动版本**：镜像按 CUDA 12.x 构建，驱动需 ≥525（`nvidia-smi` 左上角有版本）。
4. **单句长度**：breeze-tts `max_new_tokens=1500` ≈ 120 秒音频上限；声场单请求默认 90s 超时。
   台词控制在 ~300 字以内，长旁白先拆句。
5. **并发**：breeze-tts 单并发，多请求返回 409（adapter 内已自动退避）。要提速：单卡跑多个
   `breeze_infer.api` 实例（每个约 8~15 GiB 显存，40G 卡可跑 2~3 个）换端口，adapter 相应多起几个，
   声场按项目分实例；或后续在 adapter 前挂轮询。
6. **npm start 失败**：构建机 `npm run build` 没成功时，目标机用 `npm run dev`（声场日志会提示）。
7. **导入小说报「先配置文本模型」**：设置页文本模型没配或「测试连接」没通过；声场不做规则兜底拆解。
8. **压测报「角色还没注册音色」**：先在声场里克隆音色（音色文件在 adapter 的 `voices/<id>.wav+txt`），
   或 `POST http://127.0.0.1:4180/voices` 注册，再跑。

## 7. 服务拓扑

```
浏览器 ── 127.0.0.1:4173/4174 shengchang (Node 24, SQLite+FFmpeg 混音)
              │ 语音引擎 = 本机 Breeze
              ▼
         127.0.0.1:4180 adapter (python3, 停顿兜底/PCM→WAV/指令兜底)
              ▼
         127.0.0.1:7860 breeze-tts docker 容器 (A100, 单并发, 24kHz PCM)
   小说拆解 ──────────────► 内网 DeepSeek-4.1-flash (OpenAI 兼容)
```
