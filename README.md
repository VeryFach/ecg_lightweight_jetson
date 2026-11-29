# ECG Lightweight Jetson

Kode penelitian untuk klasifikasi enam kelas ritme EKG menggunakan model DSCNN, MobileNetV2, dan ShuffleNetV2 dalam konfigurasi baseline dan knowledge distillation. Folder `models/` berisi model ONNX FP32, INT8 QDQ, dan graph mixed precision.

## Isi

- `app.py`, `ui_backend.py`: antarmuka Streamlit dan penanganan input.
- `infer.py`, `frozen/`, `normalization_stats.json`: inferensi referensi dan prapemrosesan EKG.
- `models/`: model ONNX yang disertakan dalam repository.
- `Dockerfile`: rancangan container untuk lingkungan Jetson.

## Status

Paket ini adalah subset dari rilis penelitian dan **belum siap dijalankan secara lengkap**. `app.py` membutuhkan folder `reports/` yang belum disertakan; mode contoh membutuhkan data pada `raw/`. Jalur TensorRT membutuhkan `tensorrt_runner.py` dan engine yang sesuai dengan perangkat. `Dockerfile` juga merujuk pada `requirements-ui.txt` dan `verify.py` yang belum disertakan. Ketergantungan tersebut perlu dilengkapi atau kode disesuaikan sebelum menjalankan aplikasi atau membangun container. `infer.py` menggunakan ONNX Runtime CPU; graph mixed precision belum terhubung ke CLI tersebut.

Model ONNX, konfigurasi prapemrosesan, dan statistik normalisasi sengaja disertakan untuk commit. Data EKG lokal, cache, log, dan engine TensorRT tidak disertakan. Pastikan hak distribusi model dan berkas lain sebelum repository dipublikasikan.

Proyek ini digunakan untuk penelitian, bukan diagnosis klinis. Status pengujian pada Jetson tidak ditetapkan oleh paket ini.
