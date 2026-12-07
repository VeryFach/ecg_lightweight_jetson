"""Standalone six-student ECG research interface for Jetson Orin Nano."""

import hashlib
import io
import json
import sys
from pathlib import Path
from time import perf_counter

import pandas as pd
import numpy as np
import streamlit as st

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from frozen.preprocessing import LEADS
from infer import DISPLAY, MODELS, model_path, normalized_input, record_steps
from ui_backend import demo_records, predict, uploaded_steps, uploaded_tensor, zip_records


st.set_page_config(page_title="ECG Orin Nano | 6 model", layout="wide")
st.title("ECG multiresolution STFT | 6 model student")
st.caption("Paket mandiri Jetson Orin Nano: DSCNN, MobileNetV2, ShuffleNetV2; natural dan KD")
st.warning("Research use only; not a clinically validated diagnostic system. Engine precision requires inspector evidence.")


@st.cache_resource(show_spinner=False)
def cpu_session(model: str, precision: str):
    import onnxruntime as ort

    return ort.InferenceSession(str(model_path(model, precision)),
                                providers=["CPUExecutionProvider"])


def host_metrics() -> pd.DataFrame:
    return pd.DataFrame([{"model": model, "source ONNX": "included",
                          "physical classification": "verified" if model == "dscnn_natural" else "pending"}
                         for model in MODELS])


def upload_stamp(file):
    return (file.name, hashlib.sha256(file.getvalue()).hexdigest()) if file else None


def heatmap_rgb(values: np.ndarray) -> np.ndarray:
    """Color a 2D feature map for display without changing model input."""
    low, high = np.percentile(values, [1, 99])
    scaled = np.clip((values - low) / max(high - low, 1e-12), 0, 1)
    stops = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    colors = np.array([[18, 20, 52], [58, 42, 126], [33, 121, 151],
                       [92, 198, 112], [248, 224, 73]])
    return np.stack([np.interp(scaled, stops, colors[:, channel])
                     for channel in range(3)], axis=-1).astype(np.uint8)


def waveform_frame(samples: np.ndarray, rate: int, lead_index: int) -> pd.DataFrame:
    stride = max(1, len(samples) // 1500)
    indices = np.arange(0, len(samples), stride)
    return pd.DataFrame({'Waktu (s)': indices / rate,
                         'Amplitudo (mV)': samples[indices, lead_index]})


with st.expander("Status model dan batas hasil", expanded=True):
    st.dataframe(host_metrics(), hide_index=True, use_container_width=True)
    st.caption("DSCNN natural FP16: 6,209 test records, accuracy 0.924303, Macro-F1 0.804873. Other physical classification cells remain pending. Softmax scores are not clinically calibrated probabilities.")

left, right = st.columns(2)
with left:
    mode = st.radio("Input", ["Contoh ECG bawaan", "Unggah satu rekaman", "Unggah ZIP batch",
                               "Unggah tensor STFT fusi"], horizontal=False)
    source = None
    record = None
    header_file = signal_file = zip_file = tensor_file = None
    batch_records = None
    if mode == "Contoh ECG bawaan":
        demos = demo_records()
        if demos:
            source, record = st.selectbox("Rekaman", demos,
                                          format_func=lambda item: f"{item[0]} / {item[1].name}")
        else:
            st.info("No bundled ECG records. Upload a record or a fused STFT tensor.")
    elif mode == "Unggah satu rekaman":
        source = st.selectbox("Sumber", ["PTBXL", "ZHENG"])
        st.caption("PTB-XL: .hea + .dat. Zheng: .hea + .mat. Nama dasar kedua file harus sama.")
        header_file = st.file_uploader("Header ECG (.hea)", type=["hea"], key="single_header")
        extension = "dat" if source == "PTBXL" else "mat"
        signal_file = st.file_uploader(f"Sinyal (.{extension})", type=[extension], key=f"single_{extension}")
    elif mode == "Unggah ZIP batch":
        st.caption("ZIP berisi 1–8 pasangan .hea + .dat/.mat di akar arsip. manifest.csv opsional; jika ada, kolomnya record_id,dataset_source,header_file,signal_file,reference_label.")
        zip_file = st.file_uploader("Arsip ECG (.zip, maksimum 32 MiB)", type=["zip"])
        if zip_file is not None:
            try:
                batch_records = zip_records(zip_file.getvalue())
                st.success(f"{len(batch_records)} rekaman ditemukan")
                st.dataframe(pd.DataFrame([{'rekaman': item.record_id, 'sumber': item.source,
                                            'referensi': item.reference_label or '—'}
                                           for item in batch_records]), hide_index=True, use_container_width=True)
            except ValueError as exc:
                st.error(f"ZIP ditolak: {exc}")
    else:
        st.caption("Unggah tensor STFT fusi sebelum normalisasi, float32 [12,64,64].")
        tensor_file = st.file_uploader("Tensor (.npy)", type=["npy"])

with right:
    selected = st.multiselect("Model", MODELS, default=list(MODELS))
    precision = st.selectbox("Precision", ["fp32", "fp16", "int8_qdq", "mixed_qdq"],
                             format_func=lambda value: {"fp32": "FP32 ONNX", "fp16": "FP16 TensorRT",
                                                        "int8_qdq": "INT8 QDQ ONNX / TensorRT", "mixed_qdq": "Mixed QDQ TensorRT"}[value])
    mixed_selection_valid = precision != "mixed_qdq" or all(model.endswith("_kd") for model in selected)
    engine_paths = [HERE / "device_output" / "engines" / f"{model}_{precision}.plan" for model in selected]
    engine_ready = False
    if mixed_selection_valid and precision in ("fp16", "int8_qdq", "mixed_qdq") and selected and all(path.is_file() for path in engine_paths):
        from deployment import verify_engine
        try:
            engine_ready = all(bool(verify_engine(path, model, precision, model_path(model, precision)))
                               for model, path in zip(selected, engine_paths))
        except (OSError, ValueError, RuntimeError, KeyError):
            engine_ready = False
    backends = [] if precision == "fp16" or not mixed_selection_valid else ["ONNX Runtime CPU"]
    if engine_ready:
        backends.append("TensorRT")
    if not backends:
        st.info("Mixed QDQ is defined for KD students only; select KD models with conforming engines.")
    backend = st.selectbox("Backend", backends)
    if backend == "ONNX Runtime CPU":
        st.caption("ONNX Runtime CPU runs the selected source graph. FP16 TensorRT execution requires an inspected engine.")
    elif backend == "TensorRT":
        st.caption("TensorRT engine and exact live inspector evidence are verified for this selection.")

input_signature = (mode, source, str(record) if record else None, upload_stamp(header_file),
                   upload_stamp(signal_file), upload_stamp(zip_file), upload_stamp(tensor_file),
                   tuple(selected), precision, backend)
if st.session_state.get('input_signature') != input_signature:
    st.session_state.pop('dashboard_output', None)
    st.session_state['input_signature'] = input_signature

ready = (mode == 'Contoh ECG bawaan' and record is not None
         or mode == 'Unggah satu rekaman' and header_file is not None and signal_file is not None
         or mode == 'Unggah ZIP batch' and batch_records is not None
         or mode == 'Unggah tensor STFT fusi' and tensor_file is not None)
if st.button('Proses ECG dan jalankan 6 model', type='primary', disabled=not ready or not selected or not backend):
    if mode == 'Contoh ECG bawaan':
        work = [{'id': record.name, 'source': source, 'path': record, 'reference': ''}]
    elif mode == 'Unggah satu rekaman':
        work = [{'id': header_file.name.removesuffix('.hea'), 'source': source,
                 'header_name': header_file.name, 'header_bytes': header_file.getvalue(),
                 'signal_name': signal_file.name, 'signal_bytes': signal_file.getvalue(),
                 'reference': ''}]
    elif mode == 'Unggah ZIP batch':
        work = [{'id': item.record_id, 'source': item.source,
                 'header_name': item.header_name, 'header_bytes': item.header_bytes,
                 'signal_name': item.signal_name, 'signal_bytes': item.signal_bytes,
                 'reference': item.reference_label} for item in batch_records]
    else:
        work = [{'id': tensor_file.name, 'source': 'TENSOR',
                 'tensor_bytes': tensor_file.getvalue(), 'reference': ''}]

    rows, views, predictions = [], {}, {}
    progress = st.progress(0, text='Memulai preprocessing')
    for index, item in enumerate(work):
        key = f"{item['source']}::{item['id']}"
        started = perf_counter()
        try:
            if 'path' in item:
                steps = record_steps(item['path'], item['source'])
            elif 'tensor_bytes' in item:
                steps = {'raw': None, 'filtered': None, 'maps': None,
                         'fused': uploaded_tensor(item['tensor_bytes'])}
            else:
                steps = uploaded_steps(item['header_name'], item['header_bytes'],
                                       item['signal_name'], item['signal_bytes'], item['source'])
            normalized = normalized_input(steps['fused'])
            preprocessing_ms = (perf_counter() - started) * 1000
            views[key] = {'steps': steps, 'normalized': normalized[0], 'reference': item['reference']}
        except Exception as exc:
            rows.append({'rekaman': key, 'model': '', 'status': 'GAGAL PREPROCESSING',
                         'prediksi': '', 'referensi': item['reference'], 'skor top': None,
                         'preprocessing ms': None, 'forward ms': None, 'error': str(exc)})
            progress.progress((index + 1) / len(work), text=f"Memproses {index + 1}/{len(work)} rekaman")
            continue

        for model in selected:
            try:
                session = cpu_session(model, precision) if backend == 'ONNX Runtime CPU' else None
                result = predict(normalized, model, precision, backend, session=session)
                predictions[(key, model)] = result
                rows.append({'rekaman': key, 'model': model, 'status': 'OK',
                             'prediksi': result['display_label'], 'referensi': item['reference'],
                             'skor top': round(result['top_score'], 4),
                             'preprocessing ms': round(preprocessing_ms, 2),
                             'forward ms': round(result['model_forward_ms'], 2), 'error': ''})
            except Exception as exc:
                rows.append({'rekaman': key, 'model': model, 'status': 'GAGAL INFERENSI',
                             'prediksi': '', 'referensi': item['reference'], 'skor top': None,
                             'preprocessing ms': round(preprocessing_ms, 2),
                             'forward ms': None, 'error': str(exc)})
        progress.progress((index + 1) / len(work), text=f"Memproses {index + 1}/{len(work)} rekaman")
    progress.empty()
    st.session_state['dashboard_output'] = {'rows': rows, 'views': views, 'predictions': predictions}

output = st.session_state.get('dashboard_output')
if output:
    table = pd.DataFrame(output['rows'])
    st.subheader('Hasil enam model student')
    st.dataframe(table, hide_index=True, use_container_width=True)
    st.download_button('Unduh hasil CSV', table.to_csv(index=False).encode('utf-8'),
                       file_name='hasil_ecg_jetson.csv', mime='text/csv')
    st.caption('Kolom referensi berasal dari manifest pengguna dan tidak dipakai untuk inferensi. Skor top adalah softmax yang belum terkalibrasi secara klinis.')

    if output['views']:
        st.subheader('Proses sinyal 1D menjadi peta STFT 2D')
        inspected = st.selectbox('Rekaman untuk diperiksa', list(output['views']))
        lead = st.selectbox('Lead ECG', LEADS, index=1)
        lead_index = LEADS.index(lead)
        view = output['views'][inspected]
        steps = view['steps']
        st.markdown('**1. Sinyal ECG 12 lead → 2. Resampling dan filter 0,5–40 Hz → 3. STFT tiga resolusi → 4. Fusi 64×64 → 5. Normalisasi → 6. Model student**')
        if steps['raw'] is not None:
            raw_col, filtered_col = st.columns(2)
            with raw_col:
                st.markdown(f'**1. ECG asli · lead {lead} · {steps["raw_rate"]} Hz**')
                st.line_chart(waveform_frame(steps['raw'], steps['raw_rate'], lead_index),
                              x='Waktu (s)', y='Amplitudo (mV)')
            with filtered_col:
                st.markdown(f'**2. Setelah resampling dan bandpass · {lead} · 500 Hz**')
                st.line_chart(waveform_frame(steps['filtered'], steps['rate'], lead_index),
                              x='Waktu (s)', y='Amplitudo (mV)')
            st.caption('Sinyal Zheng di-resample ke 500 Hz bila perlu. Kedua grafik menampilkan nilai fisik mV.')
            st.markdown('**3. STFT Hann pada tiga resolusi, log1p magnitudo, resize dan pad ke 64×64**')
            cols = st.columns(3)
            for col, name, size, overlap in zip(cols, ('short', 'base', 'long'),
                                                 (128, 256, 512), (96, 192, 384)):
                with col:
                    st.image(heatmap_rgb(steps['maps'][name][lead_index]),
                             caption=f'{name}: jendela {size}, overlap {overlap} · {lead}',
                             width=250)
            st.caption('Setelah resize/pad, sumbu gambar adalah indeks fitur waktu dan frekuensi, bukan detik/Hz fisik. Warna untuk tampilan saja; nilai tensor tidak diubah.')
        else:
            st.info('Input .npy sudah berbentuk tensor 2D. File ECG asli tidak tersedia, sehingga waveform dan tiga peta STFT awal tidak dapat direkonstruksi.')

        fused_col, normalized_col = st.columns(2)
        with fused_col:
            st.markdown('**4. Fusi: rata-rata short + base + long**')
            st.image(heatmap_rgb(steps['fused'][lead_index]),
                     caption=f'Fused STFT 2D · {lead} · [12,64,64]', width=300)
        with normalized_col:
            st.markdown('**5. Normalisasi mean/std training fold**')
            st.image(heatmap_rgb(view['normalized'][lead_index]),
                     caption=f'Input model 2D · {lead} · [1,12,64,64]', width=300)
        st.caption('Peta fusi di kiri adalah tensor sebenarnya sebelum normalisasi; tensor kanan yang dikirim ke enam model. Skala warna tiap gambar menyesuaikan kontras tampilan.')
        buffer = io.BytesIO()
        np.save(buffer, steps['fused'])
        st.download_button('Unduh tensor STFT fusi (.npy)', buffer.getvalue(),
                           file_name=f"{inspected.replace('::', '_')}_fused_stft.npy",
                           mime='application/octet-stream')

        st.markdown('**6. Prediksi per model**')
        for model in selected:
            result = output['predictions'].get((inspected, model))
            if result is None:
                continue
            with st.expander(f"{model} · {result['display_label']} · {result['model_forward_ms']:.1f} ms"):
                st.bar_chart(pd.DataFrame({'skor softmax': result['scores']}, index=DISPLAY))
                st.json({'logits': result['logits'], 'backend': result['backend'],
                         'requested_precision': result['precision'],
                         'actual_precision_evidence': result['actual_precision_evidence']})
