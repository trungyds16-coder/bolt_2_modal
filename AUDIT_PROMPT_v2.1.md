# Prompt Thẩm Định Pipeline v2.1 (120–150+ Phức Hợp Đa Họ Virus + 41 Ca Case Study, Đa Tháng, 4 Mô Hình Mở)

Hãy đóng vai **Principal Computational Structural Biologist & MLOps Architect** (có kinh nghiệm phản biện tạp chí Q1 như *JCIM*, *Bioinformatics*, *Nature Communications* và triển khai pipeline protein folding production trên Modal/Colab Pro).

Hãy thẩm định toàn diện repo `trungyds16-coder/bolt_2_modal` (phiên bản **v2.1**, gồm `modal_pipeline.py`, `.github/workflows/run_modal.yml`, `scripts/fetch_sabdab_viral_abag.py`, `scripts/colab_a100_companion.py`, `scripts/analyze_consensus.py`, `tests/test_pipeline.py`, và thiết kế thí nghiệm **2 tầng** cho bài báo Q1) theo **6 tiêu chí nghiêm ngặt** sau. Không khen xã giao — hãy tìm bằng được lỗi tiềm ẩn còn sót, điểm yếu thống kê, hoặc bẫy đốt credit nếu có:

1. **Thiết kế cỡ mẫu & Giá trị khoa học Q1 (2-Tier Benchmark Design):**
   - Thẩm định tính hợp lý của thiết kế **2 tầng**:
     - **Tầng 1 (Benchmark định lượng, `N = 120–150` phức hợp SAbDab):** Đa họ virus (SARS-CoV-2, Influenza, HIV, RSV, Ebola/Marburg, Dengue/Zika, Nipah...), độ phân giải `<= 3.0 Å`, hậu-cutoff **`>= 2024-01-01`**, lọc trùng trình tự (`Antigen <= 70%`, `VH <= 85%`) và trần `<= 30%` mỗi họ virus.
     - **Tầng 2 (Cơ chế sinh học chuyên sâu, `N = 41` ca `data/complexes_41.csv`):** S309 + N343 glycan (`NAG-NAG-FUC`), CB6 epistasis, Panel-30 Omicron BA.1 (gồm Fab và VHH nanobody).
   - Với cỡ mẫu `120–150` kết hợp DockQ v2 so với cấu trúc thực nghiệm, liệu đã đủ sức mạnh thống kê (McNemar + Wilcoxon + Holm-Bonferroni + ROC-AUC của Consensus vs single-model `ipTM`) trước phản biện *JCIM / Bioinformatics / Nature Communications* chưa, hay còn thiếu phân tầng nào (ví dụ *apo/unbound* bias, CDR-H3 length stratification, hoặc tỷ lệ VHH)?

2. **Tính sạch Zero-Leakage & Chất lượng `scripts/fetch_sabdab_viral_abag.py`:**
   - Kiểm tra mốc `--min_date 2024-01-01` so với training cutoff thực tế của cả 4 mô hình (**Boltz-2: 2023-06-01**, **OpenFold3: 2021-09-30**, **AF2-Multimer: 2021-09-30**, **Chai-1: 2021-01-12**).
   - Kiểm tra logic tách riêng `auth_asym_id` vs `label_asym_id` trong `parse_rcsb_fasta()`, cách xử lý kháng nguyên đa chuỗi (`|`), và bộ lọc `is_redundant()`. Có nguy cơ hai phức hợp khác PDB nhưng chung epitope giống nhau lọt qua không?

3. **Tương thích CLI, Package & Schema của cả 4 mô hình trong `modal_pipeline.py`:**
   - Kiểm tra `boltz[cuda]` + YAML glycan N343 (`NAG-NAG-FUC` + `constraints: - bond:`), `openfold3` (`setup_openfold --non-interactive`, `OPENFOLD_CACHE`, `--use_msa_server true`), `colabfold` (`kalign`, `hhsuite`, `colabfold[alphafold-minus-jax]`, `jax[cuda12]`, `openmm[cuda12]`, kiểm tra `jax.default_backend() == "gpu"`), và `chai_lab` (`CHAI_DOWNLOADS_DIR`, `chai-lab fold --use-msa-server`, `scores.model_idx_*.npz`).
   - Có rủi ro nào khiến một trong 4 container build lỗi hoặc crash trên Modal Debian Slim không?

4. **Quản trị ngân sách đa tháng (\$30/tháng Modal + 200 CU Colab Pro):**
   - Kiểm tra cơ chế tách CPU setup (`max_containers=1`), CPU MSA cache (`stage=msa_cpu`), read-only Volume trên GPU (`vol.reload()`, không `vol.commit()`), giới hạn `max_containers=2..3`, và phân lô `--start-idx` + `--limit` dùng chung `done.flag` giữa Modal và `scripts/colab_a100_companion.py`.
   - Với phức hợp dài tới `max_total_len=1400` residues, GPU `L40S 48GB` / `A100-40GB` / `A100-80GB` và `timeout=1800–2400s` có bị OOM hoặc timeout ở ca >1.000 residues (nhất là ColabFold trên A100-40GB) không?

5. **Độ chuẩn xác Q1 của `scripts/analyze_consensus.py` & Atomic Checkpoint:**
   - Kiểm tra thuật toán chọn top-1 model của 4 mô hình, chuẩn hóa chuỗi `A/B/C -> A/H/L` theo trình tự, **Contact-Pair Jaccard** (bắt xoay 180°), `iRMSD`, đếm steric clash `< 2.0 Å`, `af2_pdockq`, tích hợp `DockQ v2` (`chain_map` hướng `native: model`), và hàm tính `compute_roc_auc` / `mcnemar_exact` / `holm_bonferroni`.
   - Kiểm tra hai lớp `sync_to_remote` + `upload_done_flag` (`--exclude done.flag`) xem còn kẽ hở nào gây checkpoint giả hoặc lộ `RCLONE_CONF_TEXT` không.

6. **Tuân thủ bản quyền thương mại & Checklist Smoke Test 3 nấc (`1 -> 10 -> 150`):**
   - Xác nhận lại giấy phép thương mại của 4 mô hình + công cụ phụ trợ (kể cả ràng buộc *fair-use* của `api.colabfold.com` khi mở rộng sang dịch vụ thương mại).
   - Đưa ra checklist kiểm thử 3 nấc (`1 ca -> 10 ca -> 150 ca`) với ngưỡng chi phí tối đa và tiêu chí PASS/FAIL cụ thể cho từng nấc.
