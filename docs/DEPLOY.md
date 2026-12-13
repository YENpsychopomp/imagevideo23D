# 部署與啟動流程（GPU 伺服器 + 自己的電腦）

網頁跑在 GPU 伺服器上，**只接受伺服器本機的連線**（`127.0.0.1`）。網頁沒有登入機制，所以不直接對外開放，而是從自己的電腦用 SSH 通道連進去：

```
你的電腦 瀏覽器 http://localhost:8000
        │  ssh -L 8000:localhost:8000   （加密通道，只有能 SSH 登入的人才連得到）
        ▼
GPU 伺服器 127.0.0.1:8000  ← scripts/start_web.sh（FastAPI + 3D 檢視器）
        │  subprocess
        ├─ innoconnect-mapanything env → MapAnything（GPU_ID 指定的那張卡）
        └─ innoconnect-spatiallm env   → SpatialLM
```

---

## A. 一次性安裝（每台伺服器只做一次）

| 步驟 | 指令 | 完成的判斷 |
|---|---|---|
| 1. 取得程式碼 | `git clone https://github.com/YENpsychopomp/imagevideo23D.git && cd imagevideo23D` | |
| 2. 模型資料夾 | `sudo mkdir -p /data/innoconnect/{models,hf,torch,datasets,runs} && sudo chown -R $USER:$USER /data/innoconnect` | `touch /data/innoconnect/models/.w` 不報錯 |
| 3. 建三個 env | `SPATIALLM_MODE=conda bash scripts/setup_envs.sh` | 最後印出 `config.local.yaml` 的內容 |
| 4. 下載模型 | `conda run -n innoconnect-app python scripts/download_models.py` | 印出 `torch.hub cache warmed` |
| 5. 選 GPU、輸出位置 | 編輯 `config.local.yaml`（見 B） | |
| 6. 離線驗收 | `conda run -n innoconnect-app python scripts/check_offline.py` | 兩個模型都 `PASS` |

- 第 3、4 步需要網路，之後執行時都不需要。
- 第 3 步中途斷線的話，直接重跑同一行，已經裝好的部分會沿用。
- 要強制重建某個 env：`FRESH=1 bash scripts/setup_envs.sh mapanything`。
- 系統碟空間不夠時，可以清掉安裝留下的下載快取，env 不受影響：
  ```bash
  conda clean --all -y && conda run -n innoconnect-app pip cache purge && rm -rf ~/.cache/pypoetry/cache ~/.cache/pypoetry/artifacts
  ```

## B. `config.local.yaml`（這台機器自己的設定，不進 git）

```yaml
mapanything_python: "/home/<user>/miniconda3/envs/innoconnect-mapanything/bin/python"   # setup_envs.sh 會寫
spatiallm_python: "/home/<user>/miniconda3/envs/innoconnect-spatiallm/bin/python"       # setup_envs.sh 會寫
gpu_id: "2"                            # 選一張空閒的卡：nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv
runs_dir: /data/innoconnect/runs       # job 輸出與上傳暫存檔放大硬碟，不要放系統碟
```

- `config.yaml` 的每個值都可以在這裡覆寫，也可以在指令前面用大寫環境變數臨時覆寫，例如 `GPU_ID=7`、`PORT=8090`、`LABEL_LANG=en`。
- 共用伺服器上：選到的 GPU 可用記憶體不到 20 GB 時，處理會直接停下並列出可以改用的卡，不會去搶別人正在用的 GPU。

---

## C. 每次啟動（在伺服器上）

**1. 從自己的電腦 SSH 登入，同時建立通道**（這個終端機視窗要一直開著）：

```bash
ssh -L 8000:localhost:8000 <user>@<伺服器IP>
```

**2. 在伺服器上開一個 tmux**，這樣網頁不會因為斷線而停掉：

```bash
tmux new -s innoconnect          # 之後回來用：tmux attach -t innoconnect
```

**3. 啟動網頁：**

```bash
cd ~/imagevideo23D && git pull && bash scripts/start_web.sh
```

腳本會先檢查埠號有沒有被占用，再顯示各張 GPU 和 `runs_dir` 的剩餘空間，最後印出要在你電腦上執行的 SSH 指令，然後啟動伺服器。

看到 `Uvicorn running on http://127.0.0.1:8000` 就成功了。按 `Ctrl+B` 再按 `D` 可以離開 tmux，伺服器會繼續跑。

## D. 從自己的電腦連線

| 情況 | 做法 |
|---|---|
| macOS / Linux / Windows（PowerShell 都內建 ssh） | 用 C-1 的 `ssh -L 8000:localhost:8000 <user>@<伺服器IP>`，然後瀏覽器開 **http://localhost:8000** |
| 伺服器用的不是 8000（例如 `PORT=8090`） | `ssh -L 8000:localhost:8090 <user>@<伺服器IP>`：左邊是你電腦上的埠，右邊是伺服器上的埠 |
| 你電腦的 8000 已經被占用 | `ssh -L 8800:localhost:8000 …`，然後開 http://localhost:8800 |
| 只想建通道、不需要伺服器的 shell | `ssh -N -L 8000:localhost:8000 <user>@<伺服器IP>` |
| VS Code Remote-SSH | 在 PORTS 分頁轉發 8000，VS Code 會自動幫你建通道 |

常用網址：

- 上傳頁和已完成的模型清單：`http://localhost:8000/`
- 直接開某個 job 的 3D 檢視：`http://localhost:8000/#/view/<job_id>`
- 某個 job 的 log：`http://localhost:8000/runs/<job_id>/log.txt`

## E. 不開網頁，直接用 CLI 跑

```bash
conda run --no-capture-output -n innoconnect-app python scripts/run_pipeline.py \
  --inputs samples/room.mp4 --out /data/innoconnect/runs/room1
```

- CLI 跑出來的 job 也會出現在網頁的模型清單裡（`runs_dir` 相同的話）。
- `--from-stage N`：從第 N 個 stage 開始重算。
- `--to-stage N`：只跑到第 N 個 stage。

## F. 停止與重啟

```bash
tmux attach -t innoconnect       # 回到伺服器的視窗
# Ctrl+C 停止，再執行一次 bash scripts/start_web.sh 就重啟了
```

改了 `config.local.yaml` 或 `git pull` 之後，要重啟網頁才會生效。

---

## G. 疑難排解

| 症狀 | 原因與處理 |
|---|---|
| `port 8000 is already in use` | 別的服務或上一次的 demo 還在跑。用 `PORT=8090 bash scripts/start_web.sh`，SSH 通道也要改成 `:8090` |
| 瀏覽器連不到 localhost:8000 | 先確認 SSH 視窗還開著，伺服器的 tmux 裡也還有 `Uvicorn running` |
| `bind [127.0.0.1]:8000: Address already in use`（出現在你電腦的 ssh） | 你電腦的 8000 被占用了，改成 `-L 8800:localhost:8000` |
| 網頁顯示「GPU N 只剩 … GB 可用」 | 那張卡被其他服務占用。依錯誤訊息的建議改 `config.local.yaml` 的 `gpu_id`，再重啟 |
| 網頁顯示「模型環境沒有安裝完整」 | `config.local.yaml` 的 python 路徑不對，或 env 沒裝好。重跑 `setup_envs.sh` |
| 網頁顯示「找不到模型權重」 | 執行 `scripts/download_models.py`，並確認 `MODEL_ROOT` 設定 |
| 系統碟快滿 | 確認 `runs_dir` 指向 `/data`；清掉安裝快取（見 A） |
| 處理很慢或卡住 | 看 `runs/<job_id>/log.txt`，或執行 `nvidia-smi` 確認 GPU 有沒有被其他程式搶用 |
