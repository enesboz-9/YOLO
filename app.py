"""
YOLOv8 Gerçek Zamanlı Nesne Tespiti - Gradio Uygulaması
========================================================
Bu uygulama, özel eğitilmiş YOLOv8m modeliyle araç tespiti yapar.
Tespit edilen sınıflar: araba, motosiklet, kamyon, otobüs, yaya

Hugging Face Spaces (CPU tier) üzerinde çalışacak şekilde optimize edilmiştir.
"""

import gradio as gr
import torch
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import tempfile
import os
import time
from collections import defaultdict
from html import escape
from huggingface_hub import hf_hub_download

# ─────────────────────────────────────────────
# YAPILANDIRMA — buraya kendi bilgilerini gir
# ─────────────────────────────────────────────
HF_REPO_ID    = "enesboz9/yolov8m-arac-tespiti"
MODEL_FILE    = "best.pt"
MAP50_SKORU   = "90.6"
GITHUB_LINK   = "https://github.com/enesboz-9/YOLO"
MAX_VIDEO_SN  = 60   # Maksimum video süresi (saniye)
VARSAYILAN_KUTU_KALINLIGI = 2
VARSAYILAN_VIDEO_ANALIZ_BOYUTU = 960
FRAME_ATLAMA  = 2    # Video işlemede her kaçıncı frame işlensin (1 = hepsi)

# ─────────────────────────────────────────────
# SINIF TANIMLAMALARI
# ─────────────────────────────────────────────
SINIFLAR = {
    "car": {"ad": "araba", "renk": (59, 130, 246)},
    "motorbike": {"ad": "motosiklet", "renk": (249, 115, 22)},
    "truck": {"ad": "kamyon", "renk": (248, 250, 252)},
    "bus": {"ad": "otobüs", "renk": (34, 197, 94)},
    "person": {"ad": "yaya", "renk": (168, 85, 247)},
}


def sinif_bilgisi(sonuc, sinif_id):
    model_etiketi = sonuc.names[sinif_id]
    return SINIFLAR.get(model_etiketi, {"ad": model_etiketi, "renk": (255, 255, 255)})

# ─────────────────────────────────────────────
# MODEL YÜKLEME (global, tek seferlik)
# ─────────────────────────────────────────────
model = None

def modeli_yukle():
    """
    YOLOv8 modelini Hugging Face Hub'dan indirir ve yükler.
    Uygulama başlarken bir kez çalışır; hata durumunda None döner.
    """
    global model
    try:
        from ultralytics import YOLO
        print(f"[BİLGİ] Model indiriliyor: {HF_REPO_ID}/{MODEL_FILE}")
        model_yolu = hf_hub_download(repo_id=HF_REPO_ID, filename=MODEL_FILE)
        from ultralytics.nn.tasks import DetectionModel
        torch.serialization.add_safe_globals([DetectionModel])
        model = YOLO(model_yolu)
        print("[BİLGİ] Model başarıyla yüklendi ✓")
    except Exception as hata:
        print(f"[HATA] Model yüklenemedi: {hata}")
        model = None

# Uygulama başlangıcında yükle
modeli_yukle()

# ─────────────────────────────────────────────
# YARDIMCI FONKSİYONLAR
# ─────────────────────────────────────────────

def kutu_ciz(
    goruntu_np: np.ndarray,
    tespitler,
    kutu_kalinligi: int = VARSAYILAN_KUTU_KALINLIGI,
    *,
    video_gostergeleri: bool = False,
) -> np.ndarray:
    """
    NumPy görüntüsü üzerine renkli bounding box ve etiket çizer.

    Args:
        goruntu_np: BGR formatında NumPy dizisi
        tespitler : Ultralytics inference sonucu

    Returns:
        Çizilmiş BGR NumPy dizisi
    """
    cizim = goruntu_np.copy()
    kalinlik = int(kutu_kalinligi)
    video_olcegi = max(1.0, cizim.shape[1] / 520) if video_gostergeleri else 1.0
    yazi_olcegi = 0.6 * video_olcegi
    yazi_kalinligi = max(1, round(video_olcegi))

    for kutu in tespitler[0].boxes:
        sinif_id  = int(kutu.cls[0])
        guven     = float(kutu.conf[0])
        x1, y1, x2, y2 = map(int, kutu.xyxy[0])

        sinif_bilgi = sinif_bilgisi(tespitler[0], sinif_id)
        renk  = sinif_bilgi["renk"]         # (R, G, B)
        bgr   = (renk[2], renk[1], renk[0]) # OpenCV → BGR
        etiket = f"{sinif_bilgi['ad']}  {guven:.0%}"

        # Kutu çiz
        cv2.rectangle(cizim, (x1, y1), (x2, y2), (20, 20, 20), kalinlik + 4)
        cv2.rectangle(cizim, (x1, y1), (x2, y2), bgr, kalinlik)

        if video_gostergeleri and max(x2 - x1, y2 - y1) < 28 * video_olcegi:
            merkez = ((x1 + x2) // 2, (y1 + y2) // 2)
            yaricap = round(18 * video_olcegi)
            cv2.circle(cizim, merkez, yaricap, (20, 20, 20), kalinlik + 4, cv2.LINE_AA)
            cv2.circle(cizim, merkez, yaricap, bgr, kalinlik, cv2.LINE_AA)

        # Etiket arka planı
        (genislik, yukseklik), _ = cv2.getTextSize(etiket, cv2.FONT_HERSHEY_SIMPLEX, yazi_olcegi, yazi_kalinligi)
        etiket_y = max(y1 - 10, yukseklik + 6)
        etiket_sol_ust = (x1, etiket_y - yukseklik - 6)
        etiket_sag_alt = (x1 + genislik + 6, etiket_y + 2)
        cv2.rectangle(cizim, etiket_sol_ust, etiket_sag_alt, (20, 20, 20), 4)
        cv2.rectangle(cizim, etiket_sol_ust, etiket_sag_alt, bgr, -1)

        # Açık etiket zeminlerinde koyu yazı kullan.
        metin_rengi = (20, 20, 20) if sinif_bilgi["ad"] == "kamyon" else (255, 255, 255)
        cv2.putText(cizim, etiket, (x1 + 3, etiket_y - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, yazi_olcegi, metin_rengi, yazi_kalinligi, cv2.LINE_AA)

    return cizim


def tespit_tablosu_olustur(tespitler) -> pd.DataFrame:
    """
    Tespit sonuçlarından okunabilir bir özet tablo üretir.

    Returns:
        Sınıf adı | Tespit Sayısı | Ort. Güven Skoru içeren DataFrame
    """
    sayac      = defaultdict(list)
    for kutu in tespitler[0].boxes:
        sinif_id = int(kutu.cls[0])
        guven    = float(kutu.conf[0])
        ad       = sinif_bilgisi(tespitler[0], sinif_id)["ad"]
        sayac[ad].append(guven)

    satirlar = []
    for ad, guvenler in sorted(sayac.items()):
        satirlar.append({
            "🚗 Sınıf":              ad,
            "📦 Tespit Sayısı":      len(guvenler),
            "📊 Ort. Güven Skoru":   f"{np.mean(guvenler):.1%}",
        })

    if not satirlar:
        return pd.DataFrame(columns=["🚗 Sınıf", "📦 Tespit Sayısı", "📊 Ort. Güven Skoru"])
    return pd.DataFrame(satirlar)


# ─────────────────────────────────────────────
# SEKME 1 — GÖRÜNTÜ TESPİTİ
# ─────────────────────────────────────────────

def goruntu_tespiti(goruntu: np.ndarray, confidence: float, kutu_kalinligi: int = VARSAYILAN_KUTU_KALINLIGI):
    """
    Yüklenen görüntü üzerinde nesne tespiti yapar.

    Args:
        goruntu   : Gradio'dan gelen RGB NumPy dizisi
        confidence: Minimum güven eşiği (0.1 – 0.9)

    Returns:
        (sonuc_goruntu_pil, tablo_df, durum_metni)
    """
    # Girdi doğrulama
    if goruntu is None:
        raise gr.Error("❌ Lütfen bir görüntü yükleyin.")

    if model is None:
        raise gr.Error("❌ Model yüklenemedi. Hugging Face Hub bağlantısını kontrol edin.")

    # RGB → BGR (OpenCV formatı)
    bgr = cv2.cvtColor(goruntu, cv2.COLOR_RGB2BGR)

    # Çıkarım
    baslangic = time.time()
    tespitler = model(bgr, conf=confidence, verbose=False)
    sure_ms   = (time.time() - baslangic) * 1000

    tespit_sayisi = len(tespitler[0].boxes)

    # Kutu çizimi
    sonuc_bgr = kutu_ciz(bgr, tespitler, kutu_kalinligi)
    sonuc_rgb = cv2.cvtColor(sonuc_bgr, cv2.COLOR_BGR2RGB)
    sonuc_pil = Image.fromarray(sonuc_rgb)

    # Tablo
    tablo = tespit_tablosu_olustur(tespitler)

    # Durum mesajı
    if tespit_sayisi == 0:
        durum = f"ℹ️ Hiç nesne tespit edilemedi. Güven eşiğini ({confidence:.0%}) düşürmeyi deneyin."
    else:
        durum = f"✅ {tespit_sayisi} nesne tespit edildi — İşlem süresi: {sure_ms:.0f} ms"

    return sonuc_pil, tablo, durum


# ─────────────────────────────────────────────
# SEKME 2 — VİDEO TESPİTİ
# ─────────────────────────────────────────────

def video_durumunu_ciz(frame: np.ndarray, tespit_sayisi: int | None) -> None:
    metin = "Kare atlandi" if tespit_sayisi is None else f"Tespit: {tespit_sayisi}"
    yukseklik, genislik = frame.shape[:2]
    olcek = max(0.45, genislik / 440)
    kalinlik = max(1, round(olcek * 2))
    bosluk = max(4, round(8 * olcek))
    ust = max(bosluk, round(yukseklik * 0.08))
    font = cv2.FONT_HERSHEY_SIMPLEX
    (metin_genisligi, metin_yuksekligi), taban = cv2.getTextSize(metin, font, olcek, kalinlik)
    cv2.rectangle(
        frame,
        (bosluk, ust),
        (metin_genisligi + 3 * bosluk, ust + metin_yuksekligi + taban + 2 * bosluk),
        (20, 20, 20),
        -1,
    )
    cv2.putText(frame, metin, (2 * bosluk, ust + bosluk + metin_yuksekligi),
                font, olcek, (255, 255, 255), kalinlik, cv2.LINE_AA)


def video_isle(
    video_yolu: str,
    confidence: float,
    frame_atla: bool,
    kutu_kalinligi: int = VARSAYILAN_KUTU_KALINLIGI,
    analiz_boyutu: int = VARSAYILAN_VIDEO_ANALIZ_BOYUTU,
):
    """
    Verilen video dosyasını frame frame işler, üzerine tespit kutuları çizer.

    Args:
        video_yolu: Geçici video dosyasının yolu
        confidence: Minimum güven eşiği
        frame_atla: True ise her 2. frame işlenir (hız artırır)

    Returns:
        (cikti_video_yolu, durum_metni)
    """
    # Girdi doğrulama
    if video_yolu is None:
        raise gr.Error("❌ Lütfen bir video yükleyin.")

    if model is None:
        raise gr.Error("❌ Model yüklenemedi. Hugging Face Hub bağlantısını kontrol edin.")

    cap = cv2.VideoCapture(video_yolu)
    if not cap.isOpened():
        raise gr.Error("❌ Video dosyası açılamadı. Desteklenen formatlar: mp4, avi, mov")

    # Video meta bilgileri
    fps          = cap.get(cv2.CAP_PROP_FPS) or 25
    toplam_frame = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    genislik     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    yukseklik    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    sure_sn      = toplam_frame / fps

    # Süre kontrolü
    if sure_sn > MAX_VIDEO_SN:
        cap.release()
        raise gr.Error(
            f"❌ Video çok uzun ({sure_sn:.0f} saniye). "
            f"Maksimum izin verilen süre {MAX_VIDEO_SN} saniyedir."
        )

    # Çıktı video dosyası
    cikti_dosya = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    cikti_yolu  = cikti_dosya.name
    cikti_dosya.close()

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(cikti_yolu, fourcc, fps, (genislik, yukseklik))

    atlama_adimi = FRAME_ATLAMA if frame_atla else 1
    toplam_tespit = 0
    analiz_edilen_kare = 0
    tespitli_kare = 0
    islenen_frame = 0
    baslangic     = time.time()

    while True:
        basarili, frame = cap.read()
        if not basarili:
            break

        if islenen_frame % atlama_adimi == 0:
            tespitler = model(frame, conf=confidence, imgsz=int(analiz_boyutu), verbose=False)
            kare_tespiti = len(tespitler[0].boxes)
            analiz_edilen_kare += 1
            tespitli_kare += int(kare_tespiti > 0)
            toplam_tespit += kare_tespiti
            sonuc_frame = kutu_ciz(frame, tespitler, kutu_kalinligi, video_gostergeleri=True)
        else:
            kare_tespiti = None
            sonuc_frame = frame

        video_durumunu_ciz(sonuc_frame, kare_tespiti)
        writer.write(sonuc_frame)
        islenen_frame += 1

    cap.release()
    writer.release()

    sure_toplam = time.time() - baslangic
    durum = (
        f"✅ Video işlendi! "
        f"⏱️ Süre: {sure_toplam:.1f}s | "
        f"🎬 Analiz edilen kare: {analiz_edilen_kare}/{islenen_frame} | "
        f"Tespit görülen kare: {tespitli_kare}/{analiz_edilen_kare} | "
        f"📦 Kareler boyunca toplam tespit: {toplam_tespit}"
    )
    return cikti_yolu, durum


# ─────────────────────────────────────────────
# GRADIO ARAYÜZÜ
# ─────────────────────────────────────────────

# CSS — mobil uyumlu, temiz görünüm
OZEL_CSS = """
.baslik { text-align: center; margin-bottom: 8px; }
.aciklama { text-align: center; color: #6b7280; margin-bottom: 16px; }
.footer { text-align: center; font-size: 0.85rem; color: #9ca3af; margin-top: 20px; }
.durum-kutu { padding: 10px; border-radius: 8px; background: #f0fdf4; }
"""

SINIF_RENK_ANAHTARI = " &nbsp; ".join(
    f'<span style="color:rgb{bilgi["renk"]}">■ {escape(bilgi["ad"])}</span>'
    for bilgi in SINIFLAR.values()
)

ACIKLAMA_METNI = f"""
<div class="baslik"><h2>🚗 YOLOv8 Araç Tespit Sistemi</h2></div>
<div class="aciklama">
Özel eğitilmiş <b>YOLOv8m</b> modeliyle araçları ve yayaları gerçek zamanlı tespit eder.<br>
<b>Sınıflar:</b> 
{SINIF_RENK_ANAHTARI}
</div>
"""

FOOTER_METNI = f"""
<div class="footer">
📊 mAP50: <b>{MAP50_SKORU}%</b> &nbsp;|&nbsp;
🤖 Model: YOLOv8m &nbsp;|&nbsp;
<a href="{GITHUB_LINK}" target="_blank">GitHub ↗</a>
</div>
"""

# Örnek görseller (varsa; yoksa boş liste bırak)
ORNEK_GORSELLER = []
# Örnek: ORNEK_GORSELLER = [["examples/araba.jpg", 0.4], ["examples/kamyon.jpg", 0.5]]

with gr.Blocks(title="YOLOv8 Araç Tespiti") as demo:

    gr.HTML(ACIKLAMA_METNI)

    with gr.Tabs():

        # ── SEKME 1: Görüntü ─────────────────────
        with gr.Tab("🖼️ Görüntü Tespiti"):
            with gr.Row():
                with gr.Column(scale=1):
                    goruntu_girdi = gr.Image(
                        label="Görüntü Yükle (JPG / PNG / WEBP)",
                        type="numpy",
                        image_mode="RGB",
                    )
                    conf_slider_g = gr.Slider(
                        minimum=0.1, maximum=0.9, value=0.4, step=0.05,
                        label="Güven Eşiği (Confidence Threshold)",
                        info="Düşük değer → daha fazla tespit (daha fazla yanlış pozitif riski)",
                    )
                    kutu_kalinligi_g = gr.Slider(
                        minimum=1, maximum=10, value=VARSAYILAN_KUTU_KALINLIGI, step=1,
                        label="Kutu çizgi kalınlığı (piksel)",
                    )
                    tespit_btn = gr.Button("🔍 Tespit Et", variant="primary")

                with gr.Column(scale=1):
                    goruntu_cikti = gr.Image(label="Tespit Sonucu", type="pil")
                    durum_goruntu = gr.Textbox(label="Durum", interactive=False)
                    tablo_cikti   = gr.Dataframe(
                        label="Tespit Özeti",
                        headers=["🚗 Sınıf", "📦 Tespit Sayısı", "📊 Ort. Güven Skoru"],
                    )

            tespit_btn.click(
                fn=goruntu_tespiti,
                inputs=[goruntu_girdi, conf_slider_g, kutu_kalinligi_g],
                outputs=[goruntu_cikti, tablo_cikti, durum_goruntu],
            )

            if ORNEK_GORSELLER:
                gr.Examples(
                    examples=ORNEK_GORSELLER,
                    inputs=[goruntu_girdi, conf_slider_g],
                    label="📂 Örnek Görseller",
                )

        # ── SEKME 2: Video ───────────────────────
        with gr.Tab("🎬 Video Tespiti"):
            with gr.Row():
                with gr.Column(scale=1):
                    video_girdi = gr.Video(
                        label=f"Video Yükle (MP4 / AVI / MOV — max {MAX_VIDEO_SN} sn)",
                    )
                    conf_slider_v = gr.Slider(
                        minimum=0.1, maximum=0.9, value=0.25, step=0.05,
                        label="Güven Eşiği (Confidence Threshold)",
                    )
                    kutu_kalinligi_v = gr.Slider(
                        minimum=1, maximum=10, value=VARSAYILAN_KUTU_KALINLIGI, step=1,
                        label="Kutu çizgi kalınlığı (piksel)",
                    )
                    video_analiz_boyutu = gr.Dropdown(
                        choices=[("Standart · 640", 640), ("Uzak araçlar · 960", 960),
                                 ("Küçük nesneler · 1280", 1280)],
                        value=VARSAYILAN_VIDEO_ANALIZ_BOYUTU,
                        label="Analiz çözünürlüğü",
                        info="Yüksek çözünürlük küçük nesneler için daha fazla ayrıntı kullanır ve daha uzun sürer.",
                    )
                    frame_atla_chk = gr.Checkbox(
                        label="⚡ Hızlı Mod (iki karede bir tespit)",
                        value=False,
                    )
                    video_btn = gr.Button("▶️ Videoyu İşle", variant="primary")
                    gr.Markdown(
                        f"> ⚠️ CPU üzerinde video işleme **{MAX_VIDEO_SN} saniyeye** kadar "
                        "desteklenir. Uzun videolar reddedilecektir."
                    )

                with gr.Column(scale=1):
                    video_cikti  = gr.Video(label="İşlenmiş Video")
                    durum_video  = gr.Textbox(label="Durum", interactive=False)

            video_btn.click(
                fn=video_isle,
                inputs=[video_girdi, conf_slider_v, frame_atla_chk, kutu_kalinligi_v, video_analiz_boyutu],
                outputs=[video_cikti, durum_video],
            )

    gr.HTML(FOOTER_METNI)

# ─────────────────────────────────────────────
# BAŞLATMA
# ─────────────────────────────────────────────
if __name__ == "__main__":
    demo.launch(css=OZEL_CSS)
