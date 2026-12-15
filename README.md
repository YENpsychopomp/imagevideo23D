# InnoConnect 3D Demo：住家照片 / 影片 → 3D 剖面平面圖

上傳住家照片或影片後，在**本機**產生俯視、無天花板的 3D 住家模型（牆、門窗、房間、家具家電），並在瀏覽器中旋轉、縮放、平移檢視。所有運算都在本機完成：

- 不呼叫任何第三方 API 或雲端服務
- 網頁只從本機載入 three.js（`app/static/vendor/three`），沒有 CDN
- 模型一律從 `/data/innoconnect/` 載入，執行時設定 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`，torch.hub 也改從本機快取載入（見 `pipeline/offline_hub.py`）

```
輸入 → [1 抽幀] → [2 幾何重建 MapAnything] → [3 對齊與清理] → [4 格局辨識 SpatialLM] → [5 場景組裝 GLB] → [6 網頁檢視]
```

> 狀態：程式在 macOS 上開發，模型相關的 stage 2、4 **尚未在 H200 上實際執行**。不需要模型的部分（stage 1、3、4 後處理、5、網頁、CLI）已用合成資料驗證，見「[開發與自我測試](#開發與自我測試)」。

---

## 目錄結構

```
innoconnect-3d-demo/
├── app/                 FastAPI（main.py）與前端 static/（index.html、app.js、viewer.js、vendor/three）
├── pipeline/            frames.py  recon_mapanything.py  align.py  layout_spatiallm.py
│                        rooms.py  furniture.py  scene_builder.py  preview.py
│                        runner.py（串接各 stage）  config.py  common.py  offline_hub.py
├── scripts/             setup_envs.sh  download_models.py  check_offline.py  run_pipeline.py
│                        start_web.sh  spatiallm_docker.sh  vendor_three.sh  selftest_synthetic.py
├── docker/              spatiallm.Dockerfile（主機沒有 CUDA toolkit 時使用）
├── third_party/         map-anything、SpatialLM（git clone，commit 固定在 setup_envs.sh）
├── assets/              （選用）<category>.glb，會取代程序化家具
├── samples/             測試素材（請自行放入）
├── docs/               reference.png（視覺參考）、DEPLOY.md（部署與啟動流程）
├── config.yaml          設定（可被環境變數或 config.local.yaml 覆寫）
└── runs/<job_id>/       每次執行的輸出
```

## 三個環境

MapAnything 和 SpatialLM 需要的 PyTorch 版本不同，因此分成三個 conda env。主程式透過 subprocess 呼叫各 env 的 python。

| env | 內容 | 負責 |
|---|---|---|
| `innoconnect-app` | Python 3.11、FastAPI、uvicorn、open3d、trimesh、shapely、numpy、opencv、pillow-heif、matplotlib（**不含 torch**） | stage 1、3、4 後處理、5、網頁、CLI |
| `innoconnect-mapanything` | Python 3.12、torch（cu124）、`pip install -e third_party/map-anything` | stage 2 |
| `innoconnect-spatiallm` | Python 3.11、PyTorch 2.4.1 + CUDA 12.4、torchsparse，以及 SpatialLM1.1 的 Sonata 相依套件（flash-attn、torch-scatter、spconv） | stage 4 模型推論 |

> 注意：SpatialLM **1.1** 的點雲編碼器是 Sonata，需要 flash-attn、spconv 和 torch-scatter（官方 README 的 `poe install-sonata`）。torchsparse 是 1.0 版用的。兩者都依官方 README 安裝。

## 安裝（目標機器：Linux + NVIDIA GPU）

```bash
bash scripts/setup_envs.sh
```

- 依照兩個 repo 官方 README 的步驟建立三個 env，再把各 env 的 python 路徑寫進 `config.local.yaml`
- 如果 `third_party/` 還沒有 repo，會先 clone 並 checkout 到固定 commit
- **SpatialLM env 的建置方式**：
  - 主機有 `nvcc` → 用 conda 建，conda 會一併安裝 cuda-toolkit 12.4
  - 主機沒有 `nvcc` → 用 `docker/spatiallm.Dockerfile`（`nvidia/cuda:12.4.1-devel`）建 image，stage 4 改由 `scripts/spatiallm_docker.sh` 執行。這個 wrapper 會：
    - 只開放 `GPU_ID` 指定的那張 GPU
    - 加上 `--network none`
    - 把專案目錄和 `/data/innoconnect` 以相同路徑掛進容器
  - 可以用 `SPATIALLM_MODE=conda|docker` 強制指定
- 編譯目標 GPU 架構預設 `TORCH_CUDA_ARCH_LIST=9.0`（H100/H200）

前端只需要一次（repo 內已附 `app/static/vendor/three`，three.js 0.171.0）：

```bash
bash scripts/vendor_three.sh
```

這個腳本會 `npm install three`，並只複製需要的檔案。

## 下載模型（需要網路，只做一次）

```bash
conda run -n innoconnect-app python scripts/download_models.py
```

| 下載內容 | 存放位置 |
|---|---|
| `facebook/map-anything-apache` | `/data/innoconnect/models/map-anything-apache/` |
| `manycore-research/SpatialLM1.1-Qwen-0.5B` | `/data/innoconnect/models/SpatialLM1.1-Qwen-0.5B/` |
| SpatialLM-Testset | `/data/innoconnect/datasets/SpatialLM-Testset/` |
| torch.hub 快取（MapAnything 編碼器用的 `facebookresearch/dinov2` 程式碼） | `/data/innoconnect/torch/hub/`（載入一次 MapAnything 填入） |

- 模型權重一律用 `snapshot_download(local_dir=...)` 下載
- `HF_HOME=/data/innoconnect/hf`、`TORCH_HOME=/data/innoconnect/torch`，不會寫到 `~/.cache`
- `--nc`：另外下載 `facebook/map-anything`（CC-BY-NC，只能用於研究）
- 換模型：把 `config.yaml` 的 `mapanything_model` 改成 `facebook/map-anything`。值也可以填絕對路徑

## 離線檢查（M0 驗收）

```bash
conda run -n innoconnect-app python scripts/check_offline.py
```

- 用執行時的環境變數（`HF_HUB_OFFLINE=1`、快取都在 `/data/innoconnect`）分別在兩個 env 載入模型
- 斷網方式：
  - 預設用 `unshare -rn` 放進沒有網路的 namespace
  - 另外加上 socket guard：任何非 loopback 的連線都會丟出錯誤
  - 若 `unshare` 在你的主機上影響 GPU 存取，加 `--no-netns`，只靠 socket guard
- 兩個模型都顯示 `PASS` 才算通過

## 啟動網頁

完整的每日啟動流程、SSH 通道連線和疑難排解見 **[docs/DEPLOY.md](docs/DEPLOY.md)**。

```bash
bash scripts/start_web.sh        # 在伺服器上：檢查埠號 / GPU / 硬碟後啟動
```
```bash
ssh -L 8000:localhost:8000 <user>@<伺服器IP>   # 在自己的電腦上，然後開 http://localhost:8000
```

- 預設只接受伺服器本機的連線（`host: 127.0.0.1`），因為網頁沒有登入機制
- 要讓區網直接連線，可以改成 `HOST=0.0.0.0`，但任何連得到這台伺服器的人都能上傳和檢視
- 上傳時的暫存檔放在 `runs_dir/.tmp`，不會占用系統碟的 `/tmp`

開啟網頁後：

1. **上傳**：拖放或點選，可多選照片、影片或兩者混合
2. **進度**：送出後每 2 秒更新一次，依序顯示抽幀 → 3D 重建 → 對齊 → 格局辨識 → 建模 → 完成
3. **3D 檢視**：完成後開啟

也可以直接開 `#/view/<job_id>` 檢視已完成的 job。

檢視器功能：

- OrbitControls（觸控也可以操作）
- 視角：俯視（正交相機）、斜視 45°、重設
- 牆高剖切滑桿：可從全高一路切到 1 m
- 顯示開關：房名標籤（名稱與坪數）、家具、原始點雲
- 點選家具會顯示類別與「寬 × 深 × 高」（cm）
- 下載 GLB

失敗或有提醒時，頁面會顯示原因（例如「影格太少」「找不到地板，已改用相機方向估計」），並附上 `log.txt` 連結。

API：

- `POST /api/jobs`（multipart，欄位 `files`）
- `GET /api/jobs/{id}`
- `GET /api/jobs`：已完成的 job 清單
- 靜態檔：`/runs/...`、`/static/...`

伺服器同一時間只跑一個 job（lock），job 狀態放在記憶體，同時寫一份到 `runs/<id>/status.json`。

## CLI

```bash
python scripts/run_pipeline.py --inputs a.mp4 b.mov c.jpg --out runs/my_flat
python scripts/run_pipeline.py --out runs/my_flat --from-stage 4            # 從格局辨識重跑
python scripts/run_pipeline.py --out runs/my_flat --from-stage 5 --to-stage 5
```

- Stage 編號：1 抽幀、2 重建、3 對齊、4 格局、5 場景
- 不加 `--from-stage` 時，輸出已存在的 stage 會被跳過
- 加 `--from-stage N` 時，第 N 個 stage 之後都會重算
- 輸入檔會先複製到 `runs/<name>/input/`，保留上傳順序

## 設定

`config.yaml` 的每個鍵都可以用同名的大寫環境變數覆寫，例如：

- `MODEL_ROOT`、`RUNS_DIR`、`GPU_ID`、`MAX_FRAMES`、`VIDEO_FPS`
- `MAPANYTHING_MODEL`、`SPATIALLM_MODEL`、`CONF_PERCENTILE`
- `WALL_THICKNESS`、`DEFAULT_CEILING`、`LABEL_LANG`（`zh` / `en`）、`PORT`

`config.local.yaml` 放機器相關的值（env 的 python 路徑），由 `setup_envs.sh` 產生。

## 各 stage 的輸出（`runs/<job_id>/`）

| 路徑 | 內容 |
|---|---|
| `input/` | 上傳的原始檔（`NNN_` 前綴保留順序） |
| `frames/*.jpg`、`frames/manifest.json` | 影片以 3 fps 抽幀（分段平行解碼，`decode_workers`），用 Laplacian 去掉最模糊的 30%，但每一秒至少保留最清楚的一張，再用 32×32 縮圖差異去重；影格名額依影片長度分配（總數 `MAX_FRAMES`），並依時間平均挑選。照片依 EXIF 轉正，HEIC 轉 JPG，最多 200 張。長邊縮到 1024 |
| `recon/points.ply`、`recon/cameras.json` | MapAnything 在 mask 內的世界座標點，顏色取自 `img_no_norm`；每張影格的 OpenCV cam2world pose、intrinsics、`metric_scaling_factor` |
| `aligned/scene_points.ply`、`viewer_points.ply`、`transform.json` | z 朝上、牆對齊 x/y、地板在 z=0、單位公尺；`viewer_points` 降到 50 萬點以下；`transform.json` 含 4×4 矩陣、scale 與對齊後的相機位姿 |
| `layout/spatiallm_raw.txt`、`layout/layout.json` | SpatialLM 原始輸出；用 repo 的 `Layout` 類別解析後，做牆端點吸附與去重、類別對應 |
| `scene/scene.glb`、`scene/scene.json`、`scene/preview.png` | glTF（y-up）、給網頁用的房間 / 牆 / 開口 / 物件資訊、matplotlib 俯視自檢圖 |
| `*/warnings.json`、`status.json`、`log.txt` | 各 stage 的提醒、狀態、完整 log（包含 subprocess 的輸出） |

GLB 的 node 命名：

- 牆：`wall_<i>`
- 地板：`floor_<room_id>`
- 家具：`obj_<category>_<i>`，零件是它的子 node
- 窗玻璃：`window_<i>`

## 實作重點

- **Stage 2**：照 `third_party/map-anything` 的 README 與 `scripts/demo_images_only_inference.py` 寫：
  - `MapAnything.from_pretrained(<本機目錄>)`、`load_images(paths)`
  - `model.infer(..., memory_efficient_inference=True, use_amp=True, amp_dtype="bf16", apply_mask=True, mask_edges=True, apply_confidence_mask=True, confidence_percentile=15)`
  - 單張照片也可以跑
- **Stage 3**：
  1. 上方向取相機 −Y 的平均
  2. 在最低 25% 的點裡用 RANSAC 找地板（夾角 < 20° 才採用），用它修正上方向；找不到地板時記一筆 warning
  3. Manhattan 對齊：水平法向量的角度做 90° 週期直方圖
  4. 天花板高度：先找天花板平面，找不到用 z 的 99 百分位；不在 2.2–3.5 m 就縮放到 2.7 m
  5. 裁切 → SOR（10, 1.5）→ voxel 1.5 cm
- **Stage 4**：
  - 推論照 `third_party/SpatialLM/inference.py`：`cleanup_pcd`、`preprocess_point_cloud`、`generate_layout`、`layout.translate(min_extent)`，`detect_type=all`（牆、門、窗加物件框）
  - 解析用 repo 的 `spatiallm.layout.layout.Layout`。在 app env 以 stub package 載入，不需要 torch
  - 類別清單讀 `inference.py` 的 59 類，對應表在 `pipeline/furniture.py`
  - 沒有牆時改用幾何法：occupancy grid（5 cm）→ 外輪廓 → Douglas–Peucker（5 cm）→ 吸附 0°/90°
  - SpatialLM 執行失敗時同樣走幾何法，並記 warning
- **Stage 5**：
  - 相距 35 cm 以內、互相重疊的平行牆會合成一道（SpatialLM 有時把一道厚牆的兩面當成兩道牆，`double_wall_gap`）
  - 房間切分：牆依厚度畫進 5 cm grid（門洞也封起來）→ 從外框 flood fill → connected components 大於 1.5 m² 的區塊算一個房間 → shapely 多邊形
  - 房型依房內物件投票：床、馬桶、爐具權重 3，其他 1；面積最大的臥室標為主臥
  - 牆是 box，遇到門窗切段，門窗上方補過樑、窗下方留窗台，不用 CSG
  - 地板：木紋、磁磚貼圖都用 PIL 程序化產生
  - 家具家電用 trimesh 基本形體建模（約 29 種），以公尺為單位依 SpatialLM 尺寸建模，避免桌腳或洗衣機圓門被拉伸變形
  - 家具「背面」自動朝向最近的牆，並遵守長邊或短邊的規則（例如沙發背在長邊、床頭在短邊）
  - 有 `assets/<category>.glb` 或 `assets/<type>.glb` 時改用該模型，並縮放到 bbox 大小。素材格式：glTF y-up、正面朝 +z

## 開發與自我測試

```bash
python scripts/selftest_synthetic.py
```

不需要模型。會用合成的 4 房公寓點雲測：

1. stage 3：隨機傾斜、旋轉、縮放 0.6 倍後還原，會觸發天花板縮放的 warning
2. stage 4 後處理與 stage 5：用 SpatialLM 語法的 layout 文字
3. 幾何法外牆備援

結果在 `runs/_selftest_*`，可以在網頁的「已完成的模型」裡開啟。在 macOS 上已驗證：

- 4 個房間面積與真值相同
- 房型判斷正確
- GLB 可在網頁上旋轉、縮放、剖切、點選
- Network 面板只有 `localhost` 請求

在 macOS 上 `open3d>=0.20` 需要 Homebrew 的 libusb，可改用 `open3d==0.19.0`。

## 實測時間

尚未在 H200 上執行。目標：30–60 秒的單房間影片，在單張 H200 上端到端 3 分鐘內。每次執行的各 stage 耗時會記在 `runs/<id>/status.json` 的 `timings` 和 `log.txt`。

| 輸入 | 影格數 | 抽幀 | 重建 | 對齊 | 格局 | 建模 | 總計 |
|---|---|---|---|---|---|---|---|
| 1 張照片 | | | | | | | 待測 |
| 多張照片 | | | | | | | 待測 |
| 1 段影片（單房間 30–60 s） | | | | | | | 待測 |
| 多段影片 | | | | | | | 待測 |

## 已知限制

- **單張照片**只會重建拍到的範圍，通常沒有封閉的牆，會以地板範圍當作單一房間
- SpatialLM 的訓練資料以**中國住宅公寓**為主，可能漏偵測部分家具，或把非典型格局判錯
- 尺度來自 MapAnything 的 metric 估計；天花板高度不在 2.2–3.5 m 時，會強制縮放成 2.7 m，尺寸可能有誤差
- 浴室、廚房以外沒有偵測陽台；走道是用「狹長且沒有家具的區塊」推定的
- Manhattan 對齊假設牆面互相垂直；斜牆會被當成雜訊
- 家具朝向是用「背面靠最近的牆」推定的，SpatialLM 本身不輸出正面方向
- 同一時間只跑一個 job；job 狀態放在記憶體，重啟伺服器後只能從 `runs/` 看到已完成的 job

## 授權

| 元件 | 授權 | 說明 |
|---|---|---|
| 本專案程式碼 | — | Demo 用途 |
| MapAnything 程式碼 | Apache 2.0 | |
| `facebook/map-anything-apache` 權重（預設） | Apache 2.0 | |
| `facebook/map-anything` 權重（選用） | **CC-BY-NC 4.0** | 只能用於研究 |
| SpatialLM 程式碼 | Apache 2.0 | |
| SpatialLM1.1 權重（Sonata 編碼器） | **CC-BY-NC-4.0** | 只能做**非商用展示** |
| Qwen2.5（SpatialLM-Qwen 的基底） | Apache 2.0 | |
| three.js | MIT | `app/static/vendor/three/LICENSE` |

**商用時必須替換 SpatialLM1.1 這個元件，或另外取得授權。** MapAnything 請維持 apache 版權重。
