# Báo Cáo Thẩm Định Kỹ Thuật Pipeline Ab-Ag 3-Model Consensus (v1 -> v2)

**Vai trò thẩm định:** Principal Computational Structural Biologist & MLOps Architect  
**Đối tượng thẩm định:** `AbAg_Consensus_Modal_Pipeline_v1.zip` (`modal_pipeline.py`, `.github/workflows/run_modal.yml`, `scripts/analyze_consensus.py`, `data/complexes_template.csv`)  
**Kết luận tóm tắt:** Bản v1 **KHÔNG THỂ CHẠY PRODUCTION** nếu giữ nguyên (sẽ fail ngay ở `colabfold` do thiếu JAX GPU + thiếu `hhsuite`/`kalign`, fail ở `openfold3` do chưa chạy `setup_openfold` + sai tên biến `OPENFOLD_CACHE`, có nguy cơ ghi nhầm `done.flag` khi upload dở dang, và `analyze_consensus.py` lấy sai model tốt nhất + đứt gãy hoàn toàn khi đối chiếu với dữ liệu glycan/VHH). Toàn bộ các lỗi đã được vá trong **v2.0** tại repo này.

---

## Tiêu chí 1: Tương thích CLI & Schema của từng mô hình

### 1.1 Boltz-2 (`boltz predict` & YAML)
- **Điểm đạt ở v1:** Cấu trúc `version: 1`, `sequences: - protein: id: A/H/L, sequence: ...`, và việc bỏ khối `id: L` khi `light_seq` rỗng cho VHH/nanobody là **đúng chuẩn Boltz-2 YAML**.
- **Lỗi tiềm ẩn / thiếu sót ở v1:**
  1. Image `boltz_image` chỉ cài `pip install boltz` thay vì `boltz[cuda]` — bỏ lỡ `cuequivariance` / `cuequivariance-ops-torch-cu12` kernel tăng tốc, khiến mỗi phức hợp chạy lâu hơn trên L40S.
  2. CLI không truyền `--model boltz2`, `--output_format mmcif`, `--recycling_steps`, `--diffusion_samples`, `--use_potentials`. Nếu default thay đổi theo phiên bản PyPI hoặc không cố định số sample, chi phí GPU và độ đồng nhất giữa 41 phức hợp sẽ trôi.
  3. **Thiếu hỗ trợ N343 glycan:** Bộ dữ liệu thật trong 5 notebook (`PartA` có `S309_RBD_WT` và `S309_RBD_E340K_Escape` gắn lõi glycan `NAG-NAG-FUC` tại N343) hoàn toàn bị mất thông tin đường nếu chỉ đọc 3 cột `antigen_seq, heavy_seq, light_seq`.
- **Bản vá v2:** Đổi sang `boltz[cuda]`, khóa tường minh `--model boltz2 --output_format mmcif --recycling_steps 3 --diffusion_samples 5 --use_potentials`, và bổ sung cột `glycan_n343` vào `build_boltz_yaml()` để tự động sinh 3 ligand (`G1: NAG`, `G2: NAG`, `G3: FUC`) + 3 liên kết cộng hóa trị `constraints: - bond:`.

### 1.2 OpenFold3 (`run_openfold predict` & `query.json`)
- **Điểm đạt ở v1:** Cấu trúc `queries -> <complex_id> -> chains -> {molecule_type, chain_ids, sequence}` hợp lệ với Pydantic schema (`InferenceQuerySet`, `extra: forbid`) của `aqlaboratory/openfold-3`.
- **3 lỗi nghiêm trọng ở v1:**
  1. **Không chạy `setup_openfold` trước khi `predict`:** `setup_weights()` của v1 chỉ tạo thư mục rỗng `/vol/weights/openfold3` rồi `vol.commit()`. Khi GPU A100-80GB khởi chạy `run_openfold predict`, container sẽ vừa phải tải trọng số đa-GB trên GPU đắt tiền (`$2.69/giờ`) hoặc fail nếu cần xác nhận tương tác.
  2. **Sai tên biến môi trường cache chính thức:** OpenFold3 đọc **`OPENFOLD_CACHE`** (mặc định `~/.openfold3`), còn v1 chỉ truyền `OPENFOLD_CACHE_DIR` -> dẫn tới nguy cơ A100-80GB bỏ qua `/vol/weights/openfold3` và tải lại weights vào `/root/.openfold3` mỗi lần cold-start container!
  3. **Thiếu `--use_msa_server true` và `--num_diffusion_samples`:** Không truyền rõ cờ MSA server dễ gây fail khi chạy headless hoặc thiếu `use_msas: true` trong JSON.
- **Bản vá v2:** Tách riêng `setup_openfold3_weights()` chạy trên **CPU** (`setup_openfold --non-interactive`), set **cả** `OPENFOLD_CACHE` và `OPENFOLD_CACHE_DIR`, kiểm tra thư mục weights không rỗng trước khi gọi GPU, và thêm `"use_msas": True` + `--use_msa_server true`.

### 1.3 ColabFold (`colabfold_batch` trên `debian_slim`)
- **4 lỗi chí mạng ở v1 (chắc chắn fail hoặc chạy CPU):**
  1. `pip install colabfold[alphafold]` trên `debian_slim` kéo `jaxlib` **CPU-only** hoặc lệch phiên bản CUDA 12, khiến container A100-40GB (`$2.19/giờ`) âm thầm chạy inference trên CPU và timeout ở 2400s!
  2. `apt_install("rclone", "wget", "git")` **thiếu `kalign` và `hhsuite`**. Với `colabfold_batch`, các công cụ hệ thống này cần cho xử lý alignment/reformat và template nếu bật.
  3. `pip install openmm pdbfixer` mặc định không đảm bảo plugin CUDA cho OpenMM; kết hợp `--amber --use-gpu-relax` sẽ crash hoặc rơi về CPU relax cực chậm.
  4. `setup_weights()` của v1 không tải params AF2-Multimer v3 vào `/vol/weights/colabfold` -> mỗi container GPU A100 phải tải ~3.5 GB weights khi chạy lần đầu.
- **Bản vá v2:**
  - Cài `apt_install("rclone", "wget", "git", "kalign", "hhsuite")` + `pip_install("colabfold[alphafold-minus-jax]", "jax[cuda12]", "openmm[cuda12]", "pdbfixer")`.
  - Thêm kiểm tra **fail-fast** ngay đầu `run_colabfold_one`: `assert jax.default_backend() == "gpu"` để không bao giờ đốt tiền A100 chạy CPU.
  - Thêm `setup_colabfold_weights()` trên CPU tải `alphafold2_multimer_v3` vào `/vol/weights/colabfold` trước khi bật GPU.

---

## Tiêu chí 2: Rủi ro đốt credit $30/tháng trên Modal

### 2.1 Bảng giá & Ước tính chi phí cho 41 phức hợp
Theo bảng giá Modal:
- **L40S (48GB):** `~$0.000553/s` (`$1.99/giờ`)
- **A100-40GB:** `~$0.000608/s` (`$2.19/giờ`)
- **A100-80GB:** `~$0.000747/s` (`$2.69/giờ`)

Với 41 phức hợp SARS-CoV-2 RBD + Fab/VHH (~310–440 aa tổng chiều dài):
- **Boltz-2 (L40S):** ~45–90s/phức hợp -> 41 ca ≈ `$1.00 – $2.10`.
- **ColabFold (A100-40GB, có `--amber --use-gpu-relax`, 5 models x 3 recycles):** ~180–360s/phức hợp nếu đã có MSA sẵn -> 41 ca ≈ `$4.50 – $9.00`.
- **OpenFold3 (A100-80GB, 5 diffusion samples):** ~180–420s/phức hợp -> 41 ca ≈ `$5.50 – $12.60`.
- **Tổng dự kiến cả 3 model cho 41 phức hợp:** **`$11 – $24`** — **VỪA KHÍT** gói `$30/tháng`, **NHƯNG CHỈ KHI** không bị đốt credit bởi chờ mạng MSA, lỗi chạy lại không checkpoint, hoặc timeout.

### 2.2 Gọi `--use_msa_server` trực tiếp trên GPU
- Trong v1, cả 3 hàm GPU gọi `.starmap(jobs)` không giới hạn `max_containers` (Modal Starter cho tối đa 10 GPU song song).
- **Hậu quả:** 10 GPU đồng loạt spam `api.colabfold.com` -> dễ bị HTTP 429 / nghẽn hàng đợi MMseqs2. Mỗi phút 10 container A100-80GB ngồi chờ mạng tốn **`$0.45/phút`**. Nếu nghẽn 15 phút là bay ngay ~`$6.7`.
- **Bản vá v2:**
  - Tách stage **`msa_cpu`** (`fetch_colabfold_msa_batch` với `colabfold_batch --msa-only`, `max_containers=1`, sleep 2s giữa các ca, lưu `.a3m` vào `/vol/msa/colabfold/`). Container GPU ColabFold đọc thẳng `.a3m` từ Volume (`0 giây` chờ mạng).
  - Giới hạn `max_containers=3` (Boltz-2, ColabFold) và `max_containers=2` (OpenFold3) để vừa chạy song song an toàn, vừa không bị rate-limit MMseqs2 và tránh vọt chi phí khi test nhầm.

### 2.3 Race condition của `vol.commit()` trên Volume
- Theo tài liệu Modal Volumes, Modal không có distributed file lock và áp dụng **last-write-wins**.
- Trong v1: `run_boltz2_one`, `run_openfold3_one`, `run_colabfold_one` vừa đồng thời tải weights vào `/vol/weights/...` vừa gọi `vol.commit()` ở cuối mỗi worker GPU -> **gây xung đột ghi/tải lặp trên nhiều container cùng lúc**.
- **Bản vá v2:**
  - Chỉ **CPU setup** (`max_containers=1`) và **CPU MSA** (`max_containers=1`) mới được gọi `vol.commit()`.
  - Tất cả GPU workers **chỉ gọi `vol.reload()` ở đầu hàm**, đọc weights/MSA chỉ-đọc, và **tuyệt đối không gọi `vol.commit()`**.

### 2.4 `timeout` & VRAM với phức hợp dài (800–1.500 residues)
- Với bộ hiện tại (41 ca SARS-CoV-2 RBD ~197 aa + VH/VL ~230 aa = **~430 aa**): L40S 48GB, A100-40GB, A100-80GB dư sức và `timeout=1800–2400s` đủ.
- **Cảnh báo nếu mở rộng sang Viral Spike trimer / Full-length Antigen 800–1.500 aa:**
  - `A100-40GB` với ColabFold AF2-Multimer (`num_recycle=3`) có thể **OOM** ở mốc >1.100–1.200 aa (pair representation tăng $O(N^2)$). Nếu gặp ca >900 aa cần chuyển ColabFold sang `A100-80GB` hoặc bật chunking/subbatch, và tăng `timeout=3600` (vì AMBER GPU relax + 5 models ở 1.200 aa có thể vượt 2.400s).

---

## Tiêu chí 3: Checkpoint, An toàn dữ liệu & Public Repo Hygiene

### 3.1 Rò rỉ `RCLONE_CONF_TEXT`
- Trong v1: ghi cố định `/tmp/rclone.conf` với quyền mặc định, không xóa file sau khi dùng, và dùng `subprocess.run(..., check=True)` không bắt lỗi: nếu `rclone` crash và in commandline/stderr, không kiểm soát được log.
- **Bản vá v2:** Tạo file tạm qua `tempfile.mkstemp`, đặt quyền `os.chmod(conf_path, 0o600)`, luôn dọn trong `finally: _cleanup_rclone_conf(conf_path)`, không bao giờ truyền `-vv`/`--dump`, và không bao giờ `print` biến môi trường.

### 3.2 Lỗ hổng ghi nhầm `done.flag` khi OOM / timeout / upload lỗi
- Trong v1:
  ```python
  (out_dir / "done.flag").write_text("ok")
  sync_to_remote(str(out_dir), ...)
  ```
  - Nếu `boltz` / `openfold` / `colabfold` thoát 0 nhưng chỉ tạo folder rỗng hoặc file lỗi 0 byte, `done.flag` vẫn được ghi và upload -> lần sau skip vĩnh viễn!
  - Nếu `rclone copy` upload `done.flag` lên trước rồi rớt mạng hoặc timeout trước khi upload xong `.cif`/`.pdb`, remote có `done.flag` nhưng **thiếu file cấu trúc**!
- **Bản vá v2 (Atomic Two-Phase Commit):**
  1. `validate_struct_outputs()` kiểm tra có ít nhất 1 file `.cif`/`.pdb` dung lượng `>= 1024 bytes`.
  2. `sync_to_remote()` chạy `rclone copy ... --exclude done.flag` đẩy toàn bộ cấu trúc + JSON điểm số lên trước.
  3. **Chỉ sau khi `rclone copy` exit 0**, `upload_done_flag()` mới ghi JSON metadata (số file, tổng byte, timestamp UTC) và đẩy riêng thành `done.flag` qua `rclone copyto`.

### 3.3 Lộ token trong workspace hiện tại (CẢNH BÁO KHẨN)
- Trong thư mục `d:\boltz_2_kaggle_nvdia` đang có file `modal token set --token-id ak-grIZI.txt` chứa `MODAL_TOKEN_ID` và `MODAL_TOKEN_SECRET` dạng plaintext!
- **Đã chặn** trong `.gitignore` của repo cha và repo `bolt_2_modal` mới, nhưng bạn **BẮT BUỘC** phải đưa token vào **GitHub Secrets** rồi xóa file `.txt` này (hoặc xoay/revoke token mới trên Modal Dashboard nếu từng copy lên nơi khác).

---

## Tiêu chí 4: Tính chính xác của `scripts/analyze_consensus.py` cho bài báo Q1

### 4.1 Các lỗi khoa học trong v1
1. **`find_first_struct()` lấy bừa `hits[0]` theo thứ tự bảng chữ cái:**
   - Boltz-2 xuất `model_0..model_4`, nhưng `model_0` **chưa chắc là model có `confidence_score` cao nhất**.
   - ColabFold xuất cả `*_unrelaxed_rank_001_*` lẫn `*_relaxed_rank_001_*`: theo thứ tự ASCII, chữ **`r`** (`relaxed`) đứng trước **`u`** (`unrelaxed`), nhưng nếu có thêm file trung gian hoặc `rank_002` khác tên, `sorted(...)[0]` dễ bốc nhầm model chưa relax hoặc không phải `rank_001`.
   - OpenFold3 có nhiều seed/sample, cần chọn theo `sample_ranking_score` trong `*_confidences_aggregated.json`.
2. **Lệch tên chuỗi (Chain ID remapping):**
   - Boltz-2 và OpenFold3 giữ đúng chain ID `A` (Antigen), `H` (Heavy), `L` (Light).
   - **`colabfold_batch` đánh lại chain ID tuần tự thành `A`, `B`, `C`** (trong đó `B` = Heavy, `C` = Light). Bản v1 giả định `chain.id == "A"` là antigen còn mọi chuỗi khác gộp chung vào `ab_atoms`, làm **mất phân biệt H vs L** và **không thể tính paratope hoặc contact-pair** giữa các mô hình!
3. **Lệch đánh số residue & hetero/glycan:**
   - Bản v1 lặp `for atom in chain.get_atoms()` không lọc `res.id[0] == " "`: nếu chuỗi A có N343 glycan hoặc ion/nước gắn cùng chain ID hoặc lệch offset numbering (vd PDB auth_seq_id 333..529 vs 1..197), `(chain.id, res.id[1])` sẽ lệch hoàn toàn giữa Boltz-2 và ColabFold.
4. **Thiếu phát hiện đảo ngược hướng 180° (Orientation flip):**
   - Hai mô hình có thể chạm đúng **cùng 1 epitope trên Antigen** (Epitope Jaccard = `0.85`), nhưng một mô hình đặt **VH/VL xoay 180°** hoặc đảo vị trí CDR-H3 vs CDR-L3! Nếu chỉ báo cáo Epitope Jaccard `< 5 Å`, phản biện Q1 (JCIM/Bioinformatics) sẽ bác ngay lập tức.

### 4.2 Nâng cấp Q1 trong `scripts/analyze_consensus.py` (v2)
- **Top-rank selector riêng từng model:** đọc `confidence_*.json` (Boltz-2), `*_confidences_aggregated.json` (OpenFold3), `*_scores_rank_001_*.json` + `*_relaxed_rank_001_*.pdb` (ColabFold).
- **Chuẩn hóa chuỗi & chỉ số residue:** đối chiếu chuỗi theo trình tự từ `--csv_path` (hoặc positional fallback `A/B/C -> A/H/L`), chỉ giữ amino acid chuẩn (`res.id[0] == " "`), quy về **1-based canonical index**.
- **Bộ chỉ số chuẩn Q1 đầy đủ:**
  - `ep_jaccard_*` & `mean_epitope_jaccard` (< 5.0 Å heavy-atom)
  - `mean_paratope_jaccard` (< 5.0 Å trên H và L)
  - `pair_jaccard_*` & `mean_contact_pair_jaccard` — so khớp chính xác cặp `(ag_idx, ab_chain, ab_idx)` -> **bắt được ca xoay 180°** (`Orientation_Disagreement` tier!)
  - `irmsd_bo_A`, `irmsd_bc_A`, `irmsd_oc_A` — Interface Cα RMSD (sau khi chồng khớp chuỗi Antigen A bằng `Bio.PDB.Superimposer`)
  - `clashes_boltz2`, `clashes_of3`, `clashes_af2` — đếm số cặp nguyên tử nặng liên chuỗi va chạm `< 2.0 Å`
  - `boltz2_iptm`, `of3_iptm`, `af2_iptm`, `af2_pdockq` (Bryant et al. 2022)
  - Gợi ý thêm khi chạy local có thư viện `DockQ` (MIT license): có thể bổ sung cột `DockQ` v2 đối chiếu cấu trúc thực nghiệm (như 6WPS/7JX3 cho S309).

---

## Tiêu chí 5: Tuân thủ giấy phép thương mại (License & IP Cleanliness)

| Thành phần | License | Thương mại hóa? | Điều kiện / Lưu ý quan trọng |
| :--- | :--- | :--- | :--- |
| **Boltz-2** (code & weights) | MIT | **Được phép** | Giữ thông báo bản quyền MIT. |
| **OpenFold3** (code & weights) | Apache 2.0 | **Được phép** | Giữ thông báo Apache 2.0 + NOTICE (nếu phân phối lại). |
| **ColabFold** (code) | MIT | **Được phép** | Giữ thông báo MIT. |
| **AlphaFold2-Multimer v3 weights** | **CC BY 4.0** | **Được phép** | Bắt buộc **ghi công/trích dẫn (Attribution)** DeepMind theo CC BY 4.0. *(Khác AF3 vốn cấm thương mại).* |
| **OpenMM / PDBFixer / Biopython / DockQ** | MIT / LGPL / BSD / MIT | **Được phép** | Sạch cho chạy dịch vụ backend/pipeline. |
| **Public MMseqs2 Server (`api.colabfold.com`)** | **Academic Fair-Use (Không có SLA thương mại)** | **RỦI RO KHI SCALE THƯƠNG MẠI** | Server miễn phí của Söding Lab giới hạn lưu lượng, **không có SLA**, không phù hợp cho pipeline thương mại khối lượng lớn hoặc trình tự bảo mật (vì gửi chuỗi ra ngoài). **Giải pháp thương mại sau này:** tự host local MMseqs2 + ColabFoldDB/UniRef30 (~1 TB). |

---

## Tiêu chí 6: Kế hoạch Smoke Test 5 Bước (1 phức hợp mẫu trước khi chạy 41 phức hợp)

Dùng phức hợp số 1 (`01_S309_RBD_WT`, có cả `A`, `H`, `L` và `glycan_n343=true`) với `limit=1, offset=0`:

1. **Bước 1 — Setup Weights CPU (`stage=setup_weights, model_filter=all`)**
   - **PASS:** Container CPU hoàn thành với exit code 0; log báo số file > 0 trong `/vol/weights/{boltz2,openfold3,colabfold}`; chi phí GPU = `$0.00`.
   - **FAIL:** Lỗi download/timeout hoặc 1 trong 3 thư mục có 0 file -> dừng, kiểm tra kết nối/tar path trước khi chạm GPU.
2. **Bước 2 — Pre-compute MSA CPU (`stage=msa_cpu, model_filter=colabfold, limit=1`)**
   - **PASS:** Tạo được file `.a3m` khác 0 byte trong `/vol/msa/colabfold/01_S309_RBD_WT/` trên CPU, không tốn 1 giây GPU nào.
   - **FAIL:** HTTP 429/timeout từ `api.colabfold.com` hoặc không có `.a3m` -> sửa retry/chờ server ổn định trước khi bật GPU.
3. **Bước 3 — Smoke Boltz-2 GPU L40S (`stage=boltz2, limit=1, diffusion_samples=2` hoặc `5`)**
   - **PASS:** Thời gian chạy < 180s (tốn < `$0.10`), có file `*_model_*.cif` (>= 1 KB) + `confidence_*.json` trên Drive/R2, và `done.flag` xuất hiện **sau cùng**; mở `.cif` kiểm tra có đủ chuỗi `A`, `H`, `L` và 3 đơn vị đường `NAG-NAG-FUC` nối vào N343.
   - **FAIL:** Thiếu chuỗi, mất glycan, `done.flag` xuất hiện khi thiếu `.cif`, hoặc lỗi CUDA/cache -> sửa trước khi qua bước 4.
4. **Bước 4 — Smoke OpenFold3 (A100-80GB) & ColabFold (A100-40GB) (`limit=1`)**
   - **PASS:**
     - OpenFold3 không tải lại weights từ mạng (đọc từ `OPENFOLD_CACHE=/vol/weights/openfold3`), xuất `.cif` + `*_confidences_aggregated.json` + `done.flag`, chi phí < `$0.40`.
     - ColabFold pass kiểm tra `jax.default_backend() == "gpu"`, dùng thẳng `.a3m` cache (0s chờ MMseqs2), chạy xong `--amber --use-gpu-relax`, xuất `*_relaxed_rank_001_*.pdb` + `*_scores_rank_001_*.json` + `done.flag`, chi phí < `$0.30`.
   - **FAIL:** Bất kỳ container nào rơi về CPU, OOM, tải lại weights, hoặc không có `*_relaxed_rank_001_*.pdb`.
5. **Bước 5 — Kiểm tra Checkpoint Skip & Consensus Analyzer (`limit=1`)**
   - **PASS:**
     - Bấm chạy lại `stage=boltz2, limit=1`: container trả về `status: "skipped"` trong < 10s (xác nhận checkpoint hoạt động, không đốt tiền chạy lại).
     - Kéo thư mục kết quả `01_S309_RBD_WT` của 3 model về chạy `python scripts/analyze_consensus.py --results_dir <dir> --csv_path data/complexes_41.csv` -> xuất `consensus_summary.csv` đủ 24 cột (có đủ `ep_jaccard_*`, `pair_jaccard_*`, `irmsd_*`, `clashes_*`, `*_iptm`, `af2_pdockq`), không có giá trị `0` giả tạo ở `n_ep_colabfold`.
   - **FAIL:** Chạy lại không skip, hoặc `n_ep_colabfold == 0` do lệch chain ID/index.

**Chỉ khi cả 5 bước đều PASS (tổng chi phí smoke test ~`$0.80 – $1.20`) mới nâng `limit=41` (hoặc chia batch `offset=0, limit=10` ... để kiểm soát ngân sách).**
