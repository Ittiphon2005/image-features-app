# -*- coding: utf-8 -*-
"""
เว็บแอปวิเคราะห์คุณลักษณะของรูปภาพ (Visual Features Web App)
================================================================
รันคำสั่ง:   python app.py
แล้วเปิดเบราว์เซอร์ไปที่:  http://127.0.0.1:5000
"""

import io
import base64
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.feature import graycomatrix, graycoprops
from flask import Flask, request, render_template_string

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 15 * 1024 * 1024  # จำกัดไฟล์ไม่เกิน 15MB


# ----------------------------------------------------------------------
# 1) คุณลักษณะสี (Color Features)
# ----------------------------------------------------------------------
def extract_color_features(img_bgr):
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    hls = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HLS)

    def stats(channel_img, names):
        result = {}
        for i, name in enumerate(names):
            ch = channel_img[:, :, i].astype(np.float64)
            result[name] = {"mean": float(ch.mean()), "std": float(ch.std())}
        return result

    features = {
        "RGB": stats(rgb, ["R", "G", "B"]),
        "HSV": stats(hsv, ["H", "S", "V"]),
        "HLS": stats(hls, ["H", "L", "S"]),
    }
    return features, rgb, hsv, hls


# ----------------------------------------------------------------------
# 2) คุณลักษณะรูปทรง (Shape Features)
# ----------------------------------------------------------------------
def extract_shape_features(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    shapes = []
    contour_img = img_bgr.copy()
    for c in contours:
        area = cv2.contourArea(c)
        if area < 200:
            continue
        perimeter = cv2.arcLength(c, True)
        x, y, w, h = cv2.boundingRect(c)
        aspect_ratio = w / float(h) if h != 0 else 0
        circularity = (4 * np.pi * area / (perimeter ** 2)) if perimeter > 0 else 0
        hu_moments = cv2.HuMoments(cv2.moments(c)).flatten()

        shapes.append({
            "area": area,
            "perimeter": perimeter,
            "aspect_ratio": aspect_ratio,
            "circularity": circularity,
            "hu_moments": hu_moments,
        })
        cv2.drawContours(contour_img, [c], -1, (0, 255, 0), 2)

    return shapes, contour_img


# ----------------------------------------------------------------------
# 3) คุณลักษณะพื้นผิว (Texture Features) ด้วย GLCM
# ----------------------------------------------------------------------
def extract_texture_features(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    glcm = graycomatrix(
        gray, distances=[1], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=256, symmetric=True, normed=True
    )
    props = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]
    return {p: float(np.mean(graycoprops(glcm, p)[0])) for p in props}


# ----------------------------------------------------------------------
# สร้างภาพรายงานสรุป แล้วแปลงเป็น base64 เพื่อฝังในหน้าเว็บ
# ----------------------------------------------------------------------
def build_report_image_base64(img_bgr, rgb, hsv, hls, contour_img):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))

    axes[0, 0].imshow(rgb); axes[0, 0].set_title("Original (RGB)"); axes[0, 0].axis("off")
    axes[0, 1].imshow(hsv); axes[0, 1].set_title("HSV space"); axes[0, 1].axis("off")
    axes[0, 2].imshow(hls); axes[0, 2].set_title("HLS space"); axes[0, 2].axis("off")

    for i, col in enumerate(("r", "g", "b")):
        hist = cv2.calcHist([rgb], [i], None, [256], [0, 256])
        axes[1, 0].plot(hist, color=col)
    axes[1, 0].set_title("RGB Histogram")

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    axes[1, 1].imshow(gray, cmap="gray"); axes[1, 1].set_title("Grayscale (Texture)"); axes[1, 1].axis("off")

    axes[1, 2].imshow(cv2.cvtColor(contour_img, cv2.COLOR_BGR2RGB))
    axes[1, 2].set_title("Detected Shapes"); axes[1, 2].axis("off")

    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=120)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def image_to_base64(img_bgr):
    ok, buf = cv2.imencode(".png", img_bgr)
    return base64.b64encode(buf).decode("utf-8")


# ----------------------------------------------------------------------
# หน้าเว็บ (HTML Template ฝังไว้ในไฟล์เดียว)
# ----------------------------------------------------------------------
PAGE_TEMPLATE = """
<!DOCTYPE html>
<html lang="th">
<head>
<meta charset="UTF-8">
<title>วิเคราะห์คุณลักษณะของรูปภาพ (Visual Features)</title>
<style>
  body { font-family: 'Segoe UI', Tahoma, sans-serif; background:#f4f6fb; margin:0; padding:0; color:#2c3e50; }
  header { background: linear-gradient(90deg,#2b6cb0,#4299e1); color:white; padding:28px 40px; }
  header h1 { margin:0; font-size:26px; }
  .container { max-width:1000px; margin:30px auto; padding:0 20px; }
  .card { background:white; border-radius:12px; padding:28px; box-shadow:0 2px 10px rgba(0,0,0,0.06); margin-bottom:24px; }
  input[type=file] { padding:10px; border:1px dashed #90cdf4; border-radius:8px; width:100%; box-sizing:border-box; }
  button { margin-top:16px; background:#2b6cb0; color:white; border:none; padding:12px 28px; border-radius:8px; font-size:15px; cursor:pointer; }
  button:hover { background:#2c5282; }
  table { width:100%; border-collapse:collapse; margin-top:10px; }
  th, td { text-align:left; padding:8px 10px; border-bottom:1px solid #edf2f7; font-size:14px; }
  th { color:#4a5568; }
  h2 { color:#2b6cb0; border-left:5px solid #4299e1; padding-left:10px; font-size:19px; }
  img.report { width:100%; border-radius:8px; margin-top:10px; }
  .obj-box { background:#f7fafc; border-radius:8px; padding:14px 18px; margin-bottom:12px; }
  .note { color:#718096; font-size:13px; }
</style>
</head>
<body>
<header>
  <h1>🖼️ คุณลักษณะต่างๆ ของรูปภาพ (Visual Features)</h1>
  <div class="note" style="color:#e2ecfa;">Color • Shape • Texture Features</div>
</header>
<div class="container">

  <div class="card">
    <h2 style="margin-top:0;">อัปโหลดรูปภาพ</h2>
    <form action="/analyze" method="post" enctype="multipart/form-data">
      <input type="file" name="image" accept="image/*" required>
      <br>
      <button type="submit">วิเคราะห์ภาพ</button>
    </form>
    <p class="note">รองรับไฟล์ .jpg .jpeg .png .bmp ขนาดไม่เกิน 15MB</p>
  </div>

  {% if result %}
  <div class="card">
    <h2 style="margin-top:0;">ภาพต้นฉบับที่อัปโหลด</h2>
    <img class="report" src="data:image/png;base64,{{ result.original_b64 }}" style="max-width:400px;">
  </div>

  <div class="card">
    <h2 style="margin-top:0;">1) คุณลักษณะสี (Color Features)</h2>
    <table>
      <tr><th>Color Space</th><th>Channel</th><th>Mean</th><th>Std</th></tr>
      {% for space, chans in result.color.items() %}
        {% for ch, s in chans.items() %}
        <tr><td>{{ space }}</td><td>{{ ch }}</td><td>{{ "%.2f"|format(s.mean) }}</td><td>{{ "%.2f"|format(s.std) }}</td></tr>
        {% endfor %}
      {% endfor %}
    </table>
  </div>

  <div class="card">
    <h2 style="margin-top:0;">2) คุณลักษณะรูปทรง (Shape Features)</h2>
    {% if result.shapes %}
      {% for s in result.shapes %}
      <div class="obj-box">
        <b>วัตถุที่ {{ loop.index }}</b><br>
        พื้นที่ (area) = {{ "%.1f"|format(s.area) }} &nbsp;|&nbsp;
        เส้นรอบรูป (perimeter) = {{ "%.1f"|format(s.perimeter) }} &nbsp;|&nbsp;
        อัตราส่วนกว้าง/สูง = {{ "%.2f"|format(s.aspect_ratio) }} &nbsp;|&nbsp;
        ความกลม (circularity) = {{ "%.2f"|format(s.circularity) }}
      </div>
      {% endfor %}
    {% else %}
      <p>ไม่พบวัตถุที่แยกออกจากพื้นหลังได้ชัดเจน</p>
    {% endif %}
  </div>

  <div class="card">
    <h2 style="margin-top:0;">3) คุณลักษณะพื้นผิว (Texture Features - GLCM)</h2>
    <table>
      <tr><th>Property</th><th>Value</th></tr>
      {% for k, v in result.texture.items() %}
      <tr><td>{{ k }}</td><td>{{ "%.4f"|format(v) }}</td></tr>
      {% endfor %}
    </table>
  </div>

  <div class="card">
    <h2 style="margin-top:0;">รายงานสรุปแบบภาพ</h2>
    <img class="report" src="data:image/png;base64,{{ result.report_b64 }}">
  </div>
  {% endif %}

</div>
</body>
</html>
"""


@app.route("/", methods=["GET"])
def index():
    return render_template_string(PAGE_TEMPLATE, result=None)


@app.route("/analyze", methods=["POST"])
def analyze():
    file = request.files.get("image")
    if not file or file.filename == "":
        return render_template_string(PAGE_TEMPLATE, result=None)

    file_bytes = np.frombuffer(file.read(), np.uint8)
    img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if img_bgr is None:
        return "ไม่สามารถอ่านไฟล์ภาพนี้ได้ กรุณาลองไฟล์ภาพอื่น", 400

    # จำกัดขนาดภาพไม่ให้ใหญ่เกินไป (เพื่อความเร็ว)
    h, w = img_bgr.shape[:2]
    max_dim = 900
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        img_bgr = cv2.resize(img_bgr, (int(w * scale), int(h * scale)))

    color_feat, rgb, hsv, hls = extract_color_features(img_bgr)
    shapes, contour_img = extract_shape_features(img_bgr)
    texture_feat = extract_texture_features(img_bgr)

    result = {
        "original_b64": image_to_base64(img_bgr),
        "report_b64": build_report_image_base64(img_bgr, rgb, hsv, hls, contour_img),
        "color": color_feat,
        "shapes": shapes,
        "texture": texture_feat,
    }
    return render_template_string(PAGE_TEMPLATE, result=result)


if __name__ == "__main__":
    print("เปิดเบราว์เซอร์ไปที่:  http://127.0.0.1:5000")
    app.run(debug=False, host="127.0.0.1", port=5000)
