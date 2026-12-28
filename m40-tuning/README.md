# Tesla M40 × stable-diffusion.cpp（SDXL）调优记录

> [!WARNING]
> **Tesla M40 跑 SDXL 也就那样**：这份调优让 sample 129.5 → 104.5 s、vae_decode 15.5 → 4.3 s，但整图 wall 只快 ~5–6 秒（−4%），M40 别指望能快多少 😅
>
> 本目录全部内容是 **v4.1f 1214 vibe coding 产物**：只有本机 Tesla M40 实测，无任何正确性/性能保证。改动仅对 NVIDIA pre-Volta（Maxwell / Pascal）生效。

## 在哪拿

- ggml 侧实际改动（`fattn-tile.cuh`、`mm.cu`）：[zhxs502/ggml](https://github.com/zhxs502/ggml/tree/m40-tuning) 分支 `m40-tuning`，基于上游 `b9f0f9d`
- 预编译的 Windows x64 构建（只含 sm_52 cubin，配原版 `sd-cli.exe` / `sd-server.exe` / `stable-diffusion.dll`）：[release m40-tuning-v1](https://github.com/zhxs502/stable-diffusion.cpp/releases/tag/m40-tuning-v1)，需要自备 CUDA 12.x 的 `cublas64_12.dll`、`cublasLt64_12.dll`（太大没打包）
- 补丁：`ggml-m40-tuning.patch`（对 ggml 仓库根，`a/src/ggml-cuda/...`）；`sdxl-m40-tuning.patch` 是同一份 diff，路径带 `ggml/` 前缀（对 sd.cpp 源树）

## 怎么重建（Windows）

1. 取上游 stable-diffusion.cpp @ `75c49f8`，把 ggml 换成 [zhxs502/ggml @ m40-tuning](https://github.com/zhxs502/ggml/tree/m40-tuning)（等价于对 `b9f0f9d` 打 `ggml-m40-tuning.patch`）
2. `cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSD_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=52 -DSD_OPENSSL=OFF -DSD_CUDA_CUTLASS_PATH:PATH= -DSD_BUILD_SHARED_LIBS=ON -DSD_BUILD_SHARED_GGML_LIB=ON -DSD_BUILD_EXAMPLES=OFF -DSD_BUILD_PCH=OFF`（CUDA 12.8 + MSVC 19.44 实测）
3. `cmake --build build --target ggml-cuda`
4. 把 build 出来的 `ggml-cuda.dll`、`ggml-base.dll`、`ggml.dll`、`ggml-cpu.dll` 和原版 exe / `stable-diffusion.dll` 放同一目录（4 个必须整套换，见下面部署坑）

日期 2026-12-27 ～ 12-28 · 机器 ZHXS（Tesla M40 12GB，sm_52，24 SM；R5 6600H，11.3 GiB RAM，Win10；CUDA 12.8，驱动 576.57）
源：`F:\sd\src\stable-diffusion.cpp-master-1339-75c49f8` · 便携环境：`F:\sd`

## TL;DR

只重编了 `ggml-cuda.dll`（配原版的 `stable-diffusion.dll` / `sd-cli.exe` 用），改了 2 个文件：`fattn-tile.cuh`（FA 配置）和 `mm.cu`（cublas f16 路径）。加上几个不用改内核的命令行参数，**SDXL base 1024×1024 25 步：sample 129.45 → 104.50 s（−19%），vae_decode 15.48 → 4.30 s（−72%）**。

| 配置 | sample (25 步) | vae_decode | 单图 wall（含加载） |
|---|---:|---:|---:|
| 原版 exe，原参数（12-27 测） | 129.45 s（含首次懒加载 ~17.5 s） | 15.48 s | 159.6 s |
| 新 DLL + 推荐参数（`--batched-cfg off`） | **104.50 s** | **4.30 s** | **145.0 s** |
| 新 DLL + 推荐参数（batched-cfg 默认开） | 105.40 s | 4.33 s | 146.3 s |
| 新 DLL + 推荐参数 + `--cache-mode ucache`（有损） | 71.26 s | 4.33 s | 109.3 s |

- 净采样时间（扣掉首次懒加载）：4.48 → 4.18 s/步（−6.7%）。
- wall 只快 ~4%，因为 CLI 每次启动要从磁盘加载 ~30–35 s 权重；**服务器模式（`sd-server`）或批量出图才吃得到完整收益**。
- 精度：5 步同 seed 与关闭新路径相比最大像素差 2/255；25 步同 seed 图与基线不逐像素一致（采样对数值极敏感，微小差异会被放大），肉眼观感一致。
- 部署：`ggml-cuda.dll` 要连配套的 `ggml-base.dll`、`ggml.dll`、`ggml-cpu.dll` 一起放进 `F:\sd\bin\cuda12\`（四个来自同一个 build-shared，已验证 5 步输出正常：sample 20.87 s / vae 4.30 s / exit 0，出图与 test 目录版差最大 1/255）。原版 `ggml-cuda.dll`（81,010,176 B）、`ggml-base.dll`、`ggml.dll` 已备份为 `*.orig-20261228`；原来的 `ggml-cpu-<arch>.dll` 没动。
  - 坑：**不能只换 `ggml-cuda.dll`**。原版 `ggml.dll` 开后端动态加载（按 `ggml_backend_init` 这个导出找），重编的 DLL 没这个导出，单换会静默不加载 CUDA 后端 → 退回 CPU → 试图在主机内存里分配 5.1 GB 权重 → 失败（日志里 `weight residency failed to allocate a 5138094112-byte weight buffer from CPU`）。换整套就没这事。

## 推荐命令

```bat
cd /d F:\sd
set PATH=F:\sd\bin\cuda12;%PATH%
F:\sd\bin\cuda12\sd-cli.exe -m models\sd_xl_base_1.0.safetensors ^
  --vae models\vae\sdxl_vae.safetensors --vae-tiling --vae-tile-size 1024 ^
  -p "a red apple on a wooden table, photo" -n "" -W 1024 -H 1024 ^
  --steps 25 --cfg-scale 7 --sampling-method euler_a -s 42 ^
  --eager-load --attn-type flash --conv-direct vae=on --batched-cfg off
```

- `--vae-tile-size 1024`：VAE 从 15.5 s → 6.1 s（2048 一样是 6.1 s，再大没测）。
- `--conv-direct vae=on`：VAE 6.1 → 4.3 s（不动 UNet）。
- `--attn-type flash`：UNet 提速，且是下面 FA 内核改动生效的前提（默认 auto 在 M40 上选不选它看探针）。
- `--eager-load`：把加载挪到前面，总时间不变，只是让 sample 数字干净。
- `--batched-cfg off`：25 步只省 1%，想少敲参数可以不写。
- `--cache-mode ucache`：有损近似（跳过 8/25 步，日志会打 `UCache skipped 8/25 steps (1.47x estimated speedup)`）；想快可以加，画质自己看。

## 内核改动（2 个文件，都在 `ggml/src/ggml-cuda/`）

### 1. `fattn-tile.cuh`：NVIDIA fp32 FA 配置表

```c
// ggml_cuda_fattn_tile_get_config_nvidia_fp32_impl 里 F16/F16, DKQ=DV=64, ncols=32
- GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  64,  64, 32, 256, 2,  64,  64)
+ GGML_CUDA_FATTN_TILE_CONFIG_CASE(F16, F16,  64,  64, 32, 256, 2, 128,  32)
```

（参数依次为：线程数 256、occupancy 2、nbatch_fa 128、nbatch_K 32）
- 只有 cc < 700（没有 fast fp16）的 NVIDIA 才会落到 fp32 表；这张卡是 sm_52。fp16 和 AMD 的表**没动**。
- 扫过的其它配置（2 步 profile 下 FLASH_ATTN_EXT 总 ms / sample s）：原 (64,64)=1522/8.94；(128,32)=1379/8.79；(96,32)=1391/8.79；(128,16)=1385/8.80；(64,32)=1520/8.91；(256 线程 occ3 64,32)=1429/8.83；(128 线程)=3024/10.45；(512 线程)=1886/9.29。
- 收益：单 UNet 步 FA 占比约 23–28%，改动后 FA 总耗 −9%，sample −1.6%。
- 限制：block 内共享内存上限 48 KB，nbatch_fa=128 时 nbatch_K 最多 32。

### 2. `mm.cu`：pre-Volta 的 cublas F16 小批量 GEMM 路径（默认开，可用 `GGML_CUDA_CUBLAS_F16_MAXWELL=0` 关）

背景：原代码在 cc < 600 时把 F16 权重算成 F32 再调 SGEMM——每次 MUL_MAT 都要整块把权重从 f16 转成 f32。实测这些转换占了 qkv 那类 MUL_MAT 的 ~17%。Maxwell 支持 `cublasGemmEx` 的 f16×f16→f32（累加 F32、算法必须用 `CUBLAS_GEMM_DEFAULT`，`CUBLAS_GEMM_DEFAULT_TENSOR_OP` 在 Maxwell 上直接报错）。

改动：
- `ggml_cuda_cublas_preferred_type`：F16 分支对 pre-Volta NVIDIA 返回 F32（dst 写 F32，避免先写 F16 再转）。
- `ggml_cuda_mul_mat_cublas_impl`：加 `gemm_algo = (pre-Volta NVIDIA 且 compute_type==F16) ? CUBLAS_GEMM_DEFAULT : CUBLAS_GEMM_DEFAULT_TENSOR_OP`，3 处 `cublasGemmEx` 调用改用它。
- `ggml_cuda_mul_mat_cublas`：在精度/环境变量处理之前，若 `maxwell_f16_gemm && NVIDIA && cc < PASCAL && src0 F16 && dst F32 && prec != F32 && src1->ne[1] <= 1024`，则 `compute_type = GGML_TYPE_F16`。

效果（2 步 profile）：MUL_MAT 总 ms 8978 → 8648，sample 8.78 → 8.54（−2.7%）。N 扫到 1024 为止；1280/2048 反而变慢（maxwell 上 f16 GEMM 在 N=1280–2048 比 SGEMM 慢 5–8%）。

精度：激活 src1 从 F32 转 F16 参与 GEMM（累加 F32）。5 步同 seed 图对比（新路径开 vs 关）：mean 0.039/255、max 2、>2 的像素 0%。`GGML_CUDA_CUBLAS_COMPUTE_TYPE=f16` 这个环境变量走不通（Maxwell 不支持 compute 16F 的 API 路径，会报 `architectural feature absent`），所以是单独的这条显式路径。

## 没动 / 没用的

- 没自己写 SGEMM：cublas 在 M40 上实测 4.0–5.2 TFLOPS（理论 FP32 峰值 6.83，占 58–77%），手写难有作为。
- `--type f32` / 量化权重（`--type q8_0`）：无收益（f32 权重显存翻倍；q8_0 在 cc<610 不走 MMQ，走 cublas 反量化 F32）。
- `--linear-type i8`、`--disable-prefetch`、`--segmented-compute off`、`--cache-mode spectrum`：无收益。
- `--conv-direct diffusion=on`（UNet 的 conv 走 implicit GEMM）：sample 反而稍慢（22.55 vs 22.14/5 步），只对 VAE 开。
- 静态整编 sd-cli 失败（umt5.hpp 里 43.6 MB 的十六进制词表把 MSVC 的 cl 内存吃爆），所以只编了 `ggml-cuda.dll` + 原版其余 DLL 配套。

## 文件

- `ggml-cuda.dll`（50,902,016 B，只有 sm_52 cubin，sha256 `1971AA7D414FF62EE480719949C0C5565ED78CB6FCFC7AFDD3AF434C687A6BBC`）+ 配套四个 DLL `ggml-cuda.dll`、`ggml-base.dll`、`ggml.dll`、`ggml-cpu.dll` — 在 release zip 里，本仓库不存二进制
- `ggml-m40-tuning.patch` / `sdxl-m40-tuning.patch` — `mm.cu` 与 `fattn-tile.cuh` 的 unified diff（后者对 base 源树、路径带 `ggml/` 前缀；`ggml-cuda.cu` 的调试计时器已移除，不在补丁里）
- `samples\` — `base2.png`（原版 25 步）、`out25_new.png`（新 DLL 推荐参数）、`out25_ucache.png`（+ucache）、`out25_bcfg.png`（batched-cfg 开）、`out_final5b.png`（新 DLL 5 步）
- 源码改动位置：`F:\sd\src\stable-diffusion.cpp-master-1339-75c49f8\ggml\src\ggml-cuda\{mm.cu,fattn-tile.cuh}`；**已部署**到 `F:\sd\bin\cuda12\`（`ggml-cuda.dll`、`ggml-base.dll`、`ggml.dll` 原版备份 `*.orig-20261228`，另加了 `ggml-cpu.dll`）
- 重建目录保留在 `D:\_temp\sdtune\build-shared`（`ninja bin\ggml-cuda.dll`，需 vcvars64 + `D:\apps\ninja`、`D:\apps\cuda-12.8\bin` 在 PATH）；cmake 参数：`-DSD_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=52 -DSD_OPENSSL=OFF -DSD_CUDA_CUTLASS_PATH:PATH= -DSD_BUILD_SHARED_LIBS=ON -DSD_BUILD_SHARED_GGML_LIB=ON -DSD_BUILD_EXAMPLES=OFF -DSD_BUILD_PCH=OFF`

## 回滚

```bat
cd /d F:\sd\bin\cuda12
copy /y ggml-cuda.dll.orig-20261228 ggml-cuda.dll
copy /y ggml-base.dll.orig-20261228 ggml-base.dll
copy /y ggml.dll.orig-20261228 ggml.dll
del ggml-cpu.dll
```
（`del ggml-cpu.dll` 删掉我们新加的那个通用 CPU 后端；原来按架构分的 `ggml-cpu-*.dll` 没动过。源码回滚：对源树执行 `patch -R -p1 < sdxl-m40-tuning.patch`。）
