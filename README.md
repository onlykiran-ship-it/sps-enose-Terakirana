# E-NOSE SIGNAL LAB V2.0 — Multi-Dataset DSP Workstation

Laboratorium pengolahan sinyal digital interaktif untuk sinyal *Electronic Nose* (E-Nose) pada mata kuliah **Sistem Pengolahan Sinyal (SPS)**, Departemen Teknik Instrumentasi, Fakultas Vokasi, Institut Teknologi Sepuluh Nopember (ITS).

- **Dosen Pengampu**: Ahmad Radhy, S.Si., M.Si.
- **Arsitektur**:
  - **100% Python Computational DSP Engine** (`numpy`, `scipy`, `pandas`, `scikit-learn`, `h5py`, `openpyxl`, `matplotlib`)
  - **100% Native Rust Desktop GUI** (`eframe` / `egui` / `egui_plot`, Light Scientific Instrumentation Theme)
  - Komunikasi asinkron *non-blocking* via persistent `stdin`/`stdout` NDJSON worker dengan proteksi `dataset_generation`

---

## Struktur Direktori

```text
C:/ENose_Signal_Lab_2026/
├── config.toml                # Konfigurasi path, pola file diabaikan, & ambang kualitas
├── pyproject.toml             # Konfigurasi paket & pytest
├── run_tests.ps1              # Menjalankan seluruh suite pytest + cargo test + clippy
├── run_gui.ps1                # Menjalankan aplikasi desktop release (enose_signal_lab.exe)
├── Datasheets/                # 8 dataset mentah (read-only, tidak pernah ditimpa)
├── exports/                   # Hasil ekspor PNG 300 DPI, SVG, CSV, JSON, dan laporan inventaris
├── python/
│   ├── enose_lab/
│   │   ├── capabilities.py    # Matriks kapabilitas & guard 8 dataset
│   │   ├── models.py          # Unified RecordingV2 & QualityAudit
│   │   ├── loaders/           # 8 loader dinamis (abaikan __MACOSX, ._, .DS_Store)
│   │   ├── dsp/               # Stage 2 Cleaning, Operasi, Konvolusi, Filter, FFT/PSD/STFT, Fitur, PCA/Drift/ML
│   │   ├── validation.py      # Benchmark matematis vs NumPy/SciPy & uji kapabilitas
│   │   ├── exporter.py        # Ekspor PNG 300 DPI latar putih, SVG, CSV, & JSON terverifikasi
│   │   ├── worker.py          # Worker JSON persisten (stdin/stdout)
│   │   └── cli.py             # CLI audit inventaris
│   └── tests/                 # Suite unit & integrasi pytest
└── rust/
    ├── Cargo.toml
    ├── rust-toolchain.toml
    └── src/                   # Native GUI Rust (theme, icons, components, protocol, worker_client, app, views)
```

---

## Cara Menjalankan Aplikasi Desktop (GUI)

Jalankan dari PowerShell di direktori `C:\ENose_Signal_Lab_2026`:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_gui.ps1
```

Untuk memaksa build ulang binary release sebelum menjalankan:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_gui.ps1 -Rebuild
```

Atau jalankan langsung binary release:

```powershell
.\rust\target\release\enose_signal_lab.exe
```

---

## Cara Menjalankan Pengujian Lengkap (Python + Rust)

```powershell
powershell -ExecutionPolicy Bypass -File .\run_tests.ps1
```

Perintah di atas menjalankan:
1. Seluruh unit & integration test `pytest` (`python/tests/`)
2. `cargo test --offline` dan `cargo clippy --offline -- -D warnings`
3. Validation Center (`run_full_validation_suite()`) terhadap referensi NumPy/SciPy dan guard 8 dataset.

Untuk menjalankan audit inventaris seluruh 8 dataset via CLI Python:

```powershell
$env:PYTHONPATH = "C:\ENose_Signal_Lab_2026\python"
.\.venv\Scripts\python.exe -m enose_lab.cli inventory
```

---

## Ringkasan 14 Modul Laboratorium GUI

1. **01 Overview**: 8 kartu dataset pastel + diagram alur interaktif 4 tahap (`Raw -> Cleaning -> Filter -> Spectral/ML`).
2. **02 Dataset Explorer**: Pencarian rekaman, overlay multikanal, tampilan bertumpuk (*stacked*), penanda fase, dan tabel raw.
3. **03 Data Quality**: Audit `NaN`, `-5000`, *sample-and-hold*, kanal *quasi-constant*, keteraturan `dt`, dan Stage 2 Cleaning.
4. **04 Signal Operations**: Operasi `+`, `-`, `*`, *weighted*, `diff`, turunan pusat, *cross-correlation*, dan kompensasi orde-1.
5. **05 Convolution Lab**: Kernel penghalus/turunan, mode `full`/`same`/`valid`, *boundary handling*, delay, dan `|H(f)|`.
6. **06 Digital Filter Lab**: Benchmark utama dengan 3 summary card pastel, Raw/Cleaned vs Filtered + Residual tersinkronisasi sumbu-X, `|H(f)|` / Peringatan Non-LTI + deviasi lokal `|x - y|`, serta *Adaptive Filter Recommendation*.
7. **07 Frequency Analysis**: FFT berjendela, Welch PSD, STFT Viridis, pemisahan resolusi fisik `fs/N_data` vs *zero-padding* `fs/NFFT`, dan verifikasi Parseval.
8. **08 Feature Analysis**: Ekstraksi fitur waktu/tegangan & spektral (termasuk fusi asinkron `sample_id + label` untuk *Fruits & Vegetables*).
9. **09 PCA Visualization**: Scree plot, scatter PC1 vs PC2, dan *top feature loadings*.
10. **10 Dataset-Specific**: Diagnostik khusus tiap dataset (`01..08`), termasuk catatan konflik label `S000..S100` (`pork`) dan *Restricted Academic Mode* (`explosives`).
11. **11 Drift Compensation**: Khusus `calibration` — ranking koefisien Silhouette antar Batch 1 vs Batch 2 dan kompensasi drift terkalibrasi tanpa kebocoran.
12. **12 Classification & Reg.**: Evaluasi `GroupKFold` (`LDA`, `k-NN`, `Ridge`) + *permutation sanity baseline* & Confusion Matrix (diblokir otomatis pada `explosives` & `polymer`).
13. **13 Validation Center**: Benchmark matematis terhadap NumPy/SciPy & verifikasi matriks kapabilitas 8 dataset.
14. **14 Export Results**: Ekspor terverifikasi di disk (`PNG 300 DPI` latar putih, `SVG`, `Signals CSV`, `Features CSV`, `Summary JSON`).
