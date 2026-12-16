# AI CUP 2026 太陽能板瑕疵檢測與根因分析比賽（TEAM_11091）

本程式庫是 TEAM_11091 最後一次有效提交（版本代號 v3.2.2）的原始程式碼、設定檔與重現步驟。方法說明見競賽報告。

| 項目 | 內容 |
| --- | --- |
| Public Leaderboard | 0.9328829 |
| Private Leaderboard | 0.8626865（Rank 34；最終名次以主辦單位公布為準） |
| 提交檔 | 1,392 張影像、64,871 個物件（solar_panel 63,596、hotspot 1,219、crack 56） |
| SHA-256 | `23df1ae1b577b0ca1523f530b7238e7941a65d27a9294ebbc33fdf5220290757` |

程式庫**不含官方資料集與官方影像**，請自行向主辦單位取得後放入 `data/`。

---

## 1. 環境與安裝

- 作業系統：Ubuntu 24.04 LTS（64 位元）
- Python 3.12.3、PyTorch 2.14.0（CUDA 12.6）
- 所有套件以 `uv.lock` 逐版本鎖定；另附 `requirements.txt`

使用 [uv](https://docs.astral.sh/uv/)（建議）：

```bash
uv sync --locked
uv run --locked pytest -q      # 單元測試
```

或使用 pip（此時請把下文指令與腳本中的 `uv run --locked` 去掉）：

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install --extra-index-url https://download.pytorch.org/whl/cu126 -r requirements.txt
pip install -e . --no-deps
```

---

## 2. 資料與檔案放置

```text
.
├── data/                                        # 不在 Git 內
│   ├── train_set/train/{EO,IR}/{image,label}/   # 官方訓練集（1,046 組）
│   ├── test_set/test/{EO,IR}/image/             # 官方測試集（696 組，1,392 張）
│   ├── test_images.csv                          # 測試影像清單，沒有時由腳本依測試資料夾自動產生
│   ├── external/                                # 外部資料集，由 scripts/fetch_external.sh 下載
│   └── pretrained/pvhsd_p1/                     # PV-HSD-2025 作者釋出的 YOLOv8n-P1（在權重附檔內）
├── configs/
│   ├── folds/                                   # 兩種 5 折切分
│   ├── e0001_yolo11m_seg.json、v2/、v3/          # 38 個定位模型的訓練設定，以及 build_*、fusion_* 建檔設定
│   ├── selftrain/                               # 自動偽標籤（只有板框座標）與其影像清單
│   ├── thresholds/                              # 信心門檻
│   └── reasons/                                 # 根因診斷句清單
├── src/solar/                                   # 前處理、訓練、推論、融合、熱點判定、輸出
├── scripts/                                     # 完整流程的腳本（見第 3、4 節）
├── tests/                                       # 單元測試
├── docs/official/                               # 主辦單位提供的提交檔格式檢查工具（make_submission.py）
├── weights/WEIGHTS_MANIFEST.tsv                 # 44 個權重檔的說明、大小、SHA-256 與放置路徑
├── artifacts/                                   # 附檔：逐片特徵與弱標籤
├── runs/                                        # 附檔：權重與各模型的推論結果（訓練時也輸出到這裡）
└── submissions/                                 # 附檔：參考版本的預測檔（提交檔也輸出到這裡）
```

**附檔**放在本程式庫的 [Releases](https://github.com/Harrykuo1/aicup-solar-detect-public/releases)，下載後在專案根目錄解開，檔案會落在上面的位置：

| 檔案 | 內容 |
| --- | --- |
| `weights-1.tar`（1.86 GB）、`weights-2.tar`（0.70 GB） | 全部 44 個權重檔（定位模型 38 個、熱點模型 6 個） |
| `artifacts.tar.gz`（0.95 GB） | 各模型在測試影像上的推論結果、逐片特徵、彩色熱點分類器的弱標籤、參考版本的預測檔。只有座標、分數與特徵，沒有影像 |

```bash
for f in weights-*.tar; do tar -xf "$f"; done
tar -xzf artifacts.tar.gz
```

Hugging Face 的 DINOv2-Large、SigLIP-SO400M、SigLIP 2 Giant，以及 YOLO11、YOLO26、ConvNeXt-Small 的預訓練權重會在第一次使用時自動下載。

---

## 3. 從訓練到提交檔的完整指令

```bash
bash scripts/fetch_external.sh       # 1. 下載四個外部熱影像資料集（熱點模型使用）
bash scripts/run_train_all.sh 0      # 2. 訓練全部模型（參數是 GPU 編號）
bash scripts/run_predict_all.sh 0    # 3. GPU 推論：單張、4 向 TTA、逐片特徵
bash scripts/run_infer_v322.sh       # 4. CPU：融合、熱點判定、根因文字、輸出與檢查
```

`run_train_all.sh` 依序執行四個階段：

1. **監督訓練**：23 個模型，只用官方訓練集。
2. **遠拍自我訓練**：2 個 IR 模型，偽標籤依序由基礎 IR 模型與前一個遠拍模型產生。
3. **共識自我訓練**：13 個模型（IR 8、EO 5），偽標籤由多個模型的 4 向 TTA 共識產生。
4. **熱點模型**：HotCNN、RankNet（3 個種子）與兩階段 ConvNeXt-Small。

說明：

- 已存在的權重與推論結果會自動略過，中斷後可直接重跑。解開附檔後若要重新訓練或推論某個模型，先刪除它的目錄。
- 偽標籤預設使用 `configs/selftrain/` 內的檔案（最終版實際使用的版本，可由同一套程式與當時的推論結果逐位元重新產生）。`REGEN=1 bash scripts/run_train_all.sh 0` 會改用這次訓練出的模型重新產生。
- 偽標籤只有正常板外框，由程式自動產生，沒有人工標註或修改。遠拍與密集影像的清單由影像內容決定（`python -m solar.v4.image_sets`），不使用檔名、編號或順序。
- 彩色熱點分類器是線性模型，在第 4 步以 CPU 求解。它的弱標籤（`artifacts/batches_all.json`）是「某一批板子的整批命中比例」，由本隊歷次提交的 Public Leaderboard 成績換算，不含任何一片板子的答案。用來產生候選的兩個初版線性模型可用 `python -m solar.v2.head_fit` 重建。
- `artifacts/panels.npz`、`inputs.npz` 與 `submissions/` 下的參考版本是固定的中間檔，用來定義逐片特徵的列順序與各批板子，重新訓練時沿用。

---

## 4. 只用已訓練權重推論

解開全部附檔後，執行：

```bash
bash scripts/run_predict_all.sh 0    # 附檔已含推論結果時會全部略過
bash scripts/run_infer_v322.sh
```

只想由附檔的推論結果重建提交檔時，執行第二行即可，不需要 GPU。

---

## 5. 預期輸出

`submissions/v3.2.2/v3.2.2_submission.json`：1,392 張影像、64,871 個物件、6.73 MB。腳本最後會執行官方格式檢查、列出物件數，並與上表的 SHA-256 比對；也可以單獨執行：

```bash
bash scripts/verify_submission.sh submissions/v3.2.2/v3.2.2_submission.json
```

重現程度：

- **由附檔的推論結果重建**：逐位元相同。
- **由權重重新推論**：同型號 GPU 逐位元相同；不同型號 GPU 會有浮點差異，少數信心值接近門檻的板子可能改變。
- **重新訓練**：已固定種子並開啟確定性演算法；不同 GPU 或套件版本仍有隨機差異，多模型投票會吸收大部分影響。

---

## 6. 硬體與執行時間（實測）

| 工作 | 硬體 | 時間 |
| --- | --- | --- |
| 定位模型訓練（38 個） | RTX 3090（24 GB）、RTX 4070 SUPER（12 GB） | 合計 75.6 GPU 小時 |
| HotCNN、RankNet 訓練（4 個） | RTX 3090 | 每個約 10 分鐘 |
| 兩階段 ConvNeXt-Small 訓練 | RTX 3060（12 GB） | 兩階段共 30 輪（輕量微調，未獨立計時） |
| 測試影像定位推論（含 4 向 TTA） | 多數在 RTX 3060（12 GB），其餘在 RTX 3090、RTX 4070 SUPER | 約 3.4 GPU 小時 |
| SigLIP、SigLIP 2 特徵抽取 | RTX A6000（48 GB） | 約 18 分鐘 |
| 融合、熱點判定與輸出（`run_infer_v322.sh`） | AMD Ryzen 9 5950X（記憶體用量低於 11 GB） | 約 3.5 小時（各步驟實測合計） |

推論平均每張影像約 9.5 秒（GPU 推論與特徵抽取時間除以 1,392 張）。

GPU 記憶體：定位推論低於 12 GB（用量最大的 3200 px YOLO11x-seg 在 12 GB 的 RTX 4070 SUPER 上完成）；訓練的批次大小寫在設定檔內，檔名含 `_12g` 的適用 12 GB 顯示卡，其餘建議使用 24 GB 顯示卡。

---

## 7. 外部資源

| 資源 | 用途 |
| --- | --- |
| YOLO11m/l/x-seg、YOLO26m/l-seg（Ultralytics，AGPL-3.0） | 定位模型的初始權重 |
| PV-HSD-2025 資料集與作者釋出的 YOLOv8n-P1 | 熱點模型訓練；灰階近拍與彩色候選的佐證 |
| ThermoSolar-PV、Photovoltaic System Thermography、Drone（東海大學） | 熱點模型訓練 |
| DINOv2-Large、SigLIP-SO400M、SigLIP 2 Giant（Apache-2.0） | 凍結，只抽取特徵 |
| ConvNeXt-Small ImageNet 權重（torchvision） | 同欄差分分類器的初始權重 |

來源連結、授權與完整引用見競賽報告「捌」。

附檔由 `python scripts/pack_release.py` 打包；程式會核對每個權重的 SHA-256，並拒絕任何影像檔或官方資料夾內的檔案。
