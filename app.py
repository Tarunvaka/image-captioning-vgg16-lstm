"""
Image Captioning — Flask Web App
Model : try3_best_model.keras  (VGG16 encoder + LSTM decoder)
Run   : python app.py
Open  : http://127.0.0.1:5000
"""

import io, os, pickle, warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
warnings.filterwarnings("ignore")

import numpy as np
from PIL import Image

from flask import Flask, jsonify, render_template_string, request
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ── Config ────────────────────────────────────────────────────────────────────
BASE            = os.path.dirname(__file__)
OUTPUT_DIR      = os.path.join(BASE, "output")
MODEL_PATH      = os.path.join(OUTPUT_DIR, "try3_best_model.keras")
TOKENIZER_PATH  = os.path.join(OUTPUT_DIR, "try3_tokenizer.pkl")
MAX_CAPTION_LEN = 36
CNN_OUTPUT_DIM  = 4096

# ── Load once at startup ──────────────────────────────────────────────────────
print("Loading tokenizer …")
with open(TOKENIZER_PATH, "rb") as f:
    tokenizer = pickle.load(f)

print("Loading VGG16 feature extractor …")
_vgg = VGG16(weights="imagenet", include_top=True)
cnn  = Model(inputs=_vgg.inputs, outputs=_vgg.get_layer("fc2").output)

print("Loading caption model …")
caption_model = load_model(MODEL_PATH)
print("Ready.\n")


def extract_features(pil_img):
    img = pil_img.convert("RGB").resize((224, 224), Image.LANCZOS)
    arr = np.expand_dims(np.array(img, dtype=np.float32), 0)
    return cnn.predict(preprocess_input(arr), verbose=0).flatten()


def greedy_caption(feats):
    in_text = "start "
    for _ in range(MAX_CAPTION_LEN):
        seq  = tokenizer.texts_to_sequences([in_text])[0]
        seq  = pad_sequences([seq], maxlen=MAX_CAPTION_LEN).reshape(1, MAX_CAPTION_LEN)
        pred = caption_model.predict(
            [feats.reshape(1, CNN_OUTPUT_DIM), seq], verbose=0
        )
        word = tokenizer.index_word.get(int(np.argmax(pred)))
        if not word or word == "end":
            break
        in_text += " " + word
    return in_text.replace("start ", "").strip()


# ── Flask ─────────────────────────────────────────────────────────────────────
app = Flask(__name__)

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>CaptionAI — Image Captioning</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap" rel="stylesheet">
<style>
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
:root{
  --bg:#0b0d14;--surface:#13161f;--card:#1a1d2b;--border:#252839;
  --border-h:#3b3f58;--accent:#7c6ef5;--accent2:#a78bfa;
  --green:#10b981;--text:#e2e8f0;--muted:#6b7280;--r:14px;
}
body{font-family:'Inter',sans-serif;background:var(--bg);color:var(--text);min-height:100vh;line-height:1.5}

nav{
  position:sticky;top:0;z-index:100;
  background:rgba(11,13,20,.88);backdrop-filter:blur(16px);
  border-bottom:1px solid var(--border);
  padding:0 32px;height:60px;
  display:flex;align-items:center;justify-content:space-between;
}
.nav-brand{display:flex;align-items:center;gap:10px}
.nav-logo{
  width:34px;height:34px;border-radius:9px;
  background:linear-gradient(135deg,var(--accent),#c084fc);
  display:flex;align-items:center;justify-content:center;font-size:17px;
}
.nav-brand h1{font-size:.95rem;font-weight:700}
.nav-badge{
  font-size:.68rem;padding:3px 10px;
  background:rgba(124,110,245,.14);border:1px solid rgba(124,110,245,.3);
  color:var(--accent2);border-radius:20px;
}

.hero{
  text-align:center;padding:72px 24px 52px;
  background:radial-gradient(ellipse 80% 50% at 50% -10%,rgba(124,110,245,.18),transparent);
}
.hero-tag{
  display:inline-flex;align-items:center;gap:6px;
  font-size:.72rem;font-weight:500;letter-spacing:.8px;text-transform:uppercase;
  color:var(--accent2);margin-bottom:22px;
  padding:5px 14px;background:rgba(124,110,245,.1);
  border:1px solid rgba(124,110,245,.25);border-radius:20px;
}
.hero h2{
  font-size:clamp(2rem,5vw,3.2rem);font-weight:800;letter-spacing:-1px;line-height:1.1;
  background:linear-gradient(135deg,#fff 40%,var(--accent2));
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;
  margin-bottom:18px;
}
.hero p{color:var(--muted);font-size:1rem;max-width:480px;margin:0 auto 32px}
.chips{display:flex;flex-wrap:wrap;justify-content:center;gap:8px}
.chip{font-size:.72rem;padding:4px 11px;background:rgba(255,255,255,.04);border:1px solid var(--border);border-radius:20px;color:var(--muted)}

main{max-width:1060px;margin:0 auto;padding:0 20px 100px}

.upload-card{
  background:var(--card);border:1px solid var(--border);
  border-radius:var(--r);padding:28px;margin-bottom:24px;
}
.drop-zone{
  border:2px dashed var(--border);border-radius:10px;
  padding:52px 24px;text-align:center;cursor:pointer;
  transition:all .2s;position:relative;
}
.drop-zone:hover,.drop-zone.drag-over{border-color:var(--accent);background:rgba(124,110,245,.05)}
.drop-zone input{position:absolute;inset:0;opacity:0;cursor:pointer;width:100%;height:100%}
.drop-icon{font-size:2.6rem;margin-bottom:12px;display:block}
.drop-zone h3{font-size:.95rem;font-weight:600;margin-bottom:5px}
.drop-zone p{font-size:.8rem;color:var(--muted)}

.btn-generate{
  display:flex;align-items:center;justify-content:center;gap:8px;
  width:100%;margin-top:18px;padding:14px;
  background:linear-gradient(135deg,var(--accent),#9333ea);
  color:#fff;border:none;border-radius:10px;
  font-size:.95rem;font-weight:600;cursor:pointer;
  transition:opacity .2s,transform .15s;
}
.btn-generate:hover{opacity:.88;transform:translateY(-1px)}
.btn-generate:active{transform:translateY(0)}
.btn-generate:disabled{opacity:.35;cursor:not-allowed;transform:none}

.toast{display:none;margin-top:14px;padding:12px 16px;background:#2a1515;border:1px solid #7f1d1d;color:#fca5a5;border-radius:8px;font-size:.83rem}

.result{
  display:none;background:var(--card);border:1px solid var(--border);
  border-radius:var(--r);overflow:hidden;margin-bottom:28px;
  animation:fadeUp .4s ease;
}
@keyframes fadeUp{from{opacity:0;transform:translateY(14px)}to{opacity:1;transform:translateY(0)}}
.result-grid{display:grid;grid-template-columns:1fr 1fr}
@media(max-width:640px){.result-grid{grid-template-columns:1fr}}

.result-img-wrap{
  background:#0e1018;border-right:1px solid var(--border);
  padding:24px;display:flex;align-items:center;justify-content:center;min-height:260px;
}
.result-img-wrap img{
  max-width:100%;max-height:320px;border-radius:8px;
  object-fit:contain;box-shadow:0 12px 40px rgba(0,0,0,.5);
}
.result-info{padding:32px;display:flex;flex-direction:column;justify-content:center;gap:16px}
.result-label{font-size:.68rem;font-weight:700;letter-spacing:1.3px;text-transform:uppercase;color:var(--accent2)}
.result-caption{font-size:1.3rem;font-weight:500;line-height:1.55}
.result-actions{display:flex;flex-wrap:wrap;gap:10px;align-items:center}
.btn-copy,.btn-speak{
  display:inline-flex;align-items:center;gap:6px;
  padding:7px 14px;border-radius:8px;font-size:.8rem;font-weight:500;cursor:pointer;transition:all .2s;border:1px solid;
}
.btn-copy{background:rgba(255,255,255,.05);border-color:var(--border-h);color:var(--text)}
.btn-copy:hover{background:rgba(255,255,255,.09)}
.btn-speak{background:rgba(16,185,129,.1);border-color:rgba(16,185,129,.3);color:var(--green)}
.btn-speak:hover:not(:disabled){background:rgba(16,185,129,.18)}
.btn-speak:disabled{opacity:.35;cursor:not-allowed}
.result-meta{font-size:.76rem;color:var(--muted)}
.badge-ok{
  display:inline-flex;align-items:center;gap:5px;padding:4px 10px;
  background:rgba(16,185,129,.1);border:1px solid rgba(16,185,129,.2);
  color:var(--green);border-radius:20px;font-size:.72rem;font-weight:500;
}

.spinner{
  width:17px;height:17px;border:2px solid rgba(255,255,255,.25);
  border-top-color:#fff;border-radius:50%;
  animation:spin .65s linear infinite;display:none;
}
@keyframes spin{to{transform:rotate(360deg)}}

.divider{border:none;border-top:1px solid var(--border);margin:56px 0 48px}

.section-head{margin-bottom:32px}
.section-head h3{font-size:1.6rem;font-weight:800;letter-spacing:-.4px;margin-bottom:6px}
.section-head p{color:var(--muted);font-size:.9rem}

.apps-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(290px,1fr));gap:16px}
.app-card{
  background:var(--card);border:1px solid var(--border);
  border-radius:var(--r);padding:22px;position:relative;overflow:hidden;
  transition:border-color .2s,transform .2s;
}
.app-card::after{content:'';position:absolute;top:0;left:0;right:0;height:2px;background:var(--c);opacity:.8}
.app-card:hover{border-color:var(--c,var(--border));transform:translateY(-3px)}
.app-icon{font-size:1.9rem;margin-bottom:12px}
.app-title{font-size:.92rem;font-weight:700;margin-bottom:7px}
.app-desc{font-size:.8rem;color:var(--muted);line-height:1.65}

footer{border-top:1px solid var(--border);padding:24px 32px;text-align:center;font-size:.78rem;color:var(--muted)}
footer span{color:var(--accent2)}
</style>
</head>
<body>

<nav>
  <div class="nav-brand">
    <div class="nav-logo">🔍</div>
    <h1>CaptionAI</h1>
  </div>
  <span class="nav-badge">VGG16 + LSTM &middot; Flickr8k</span>
</nav>

<div class="hero">
  <div class="hero-tag">&#10022; Deep Learning &middot; NLP + Vision</div>
  <h2>Describe any image<br>with AI</h2>
  <p>Upload a photo and the model instantly generates a natural language caption using a VGG16 encoder and LSTM decoder.</p>
  <div class="chips">
    <span class="chip">&#9889; VGG16 Encoder</span>
    <span class="chip">&#128257; LSTM Decoder</span>
    <span class="chip">&#128218; Trained on Flickr8k</span>
    <span class="chip">&#129504; 8,091 Images</span>
    <span class="chip">&#128292; Greedy Decoding</span>
  </div>
</div>

<main>

  <div class="upload-card">
    <div class="drop-zone" id="dropZone">
      <input type="file" id="fileInput" accept="image/*"/>
      <span class="drop-icon">&#128444;&#65039;</span>
      <h3>Drop your image here</h3>
      <p>or click to browse &nbsp;&middot;&nbsp; JPG, PNG, WebP &nbsp;&middot;&nbsp; Max 10 MB</p>
    </div>
    <div class="toast" id="toast"></div>
    <button class="btn-generate" id="genBtn" disabled>
      <div class="spinner" id="spinner"></div>
      <span id="btnLabel">&#9889; Generate Caption</span>
    </button>
  </div>

  <div class="result" id="result">
    <div class="result-grid">
      <div class="result-img-wrap">
        <img id="resImg" src="" alt="Uploaded image"/>
      </div>
      <div class="result-info">
        <div class="result-label">Generated Caption</div>
        <div class="result-caption" id="resCaption"></div>
        <div class="result-actions">
          <button class="btn-copy" id="btnCopy">&#128203; Copy</button>
          <button class="btn-speak" id="btnSpeak" disabled>&#128266; Speak</button>
        </div>
        <span class="badge-ok">&#10003; AI Generated</span>
        <div class="result-meta" id="resMeta"></div>
      </div>
    </div>
  </div>

  <hr class="divider"/>

  <div class="section-head">
    <h3>Real-World Applications</h3>
    <p>Where image captioning creates genuine impact</p>
  </div>

  <div class="apps-grid">
    <div class="app-card" style="--c:#7c6ef5">
      <div class="app-icon">&#9855;</div>
      <div class="app-title">Accessibility for the Visually Impaired</div>
      <div class="app-desc">Screen readers powered by captioning convert photos into spoken words, giving blind and low-vision users equal access to images on social media, news sites, and documents.</div>
    </div>
    <div class="app-card" style="--c:#10b981">
      <div class="app-icon">&#128269;</div>
      <div class="app-title">Image Search &amp; Indexing</div>
      <div class="app-desc">Search engines use auto-generated captions to understand and index billions of images lacking alt text, improving discoverability and SEO for web publishers worldwide.</div>
    </div>
    <div class="app-card" style="--c:#f59e0b">
      <div class="app-icon">&#127973;</div>
      <div class="app-title">Medical Image Reporting</div>
      <div class="app-desc">Automatically generates preliminary descriptions of X-rays, MRI scans, and pathology slides — reducing radiologist workload and accelerating clinical diagnosis pipelines.</div>
    </div>
    <div class="app-card" style="--c:#3b82f6">
      <div class="app-icon">&#128241;</div>
      <div class="app-title">Social Media Auto Alt-Text</div>
      <div class="app-desc">Platforms like Facebook, Instagram, and X auto-generate alt-text for uploaded photos, making feeds accessible and improving automated content moderation quality.</div>
    </div>
    <div class="app-card" style="--c:#ec4899">
      <div class="app-icon">&#128722;</div>
      <div class="app-title">E-Commerce Product Tagging</div>
      <div class="app-desc">Online retailers auto-describe product images to fill missing metadata, power catalogue search, and generate compelling copy at scale without any manual effort.</div>
    </div>
    <div class="app-card" style="--c:#14b8a6">
      <div class="app-icon">&#128663;</div>
      <div class="app-title">Autonomous Vehicles &amp; Robotics</div>
      <div class="app-desc">Scene-description models narrate the environment in real time — pedestrians, signs, obstacles — serving as a safety and explainability layer for self-driving systems.</div>
    </div>
    <div class="app-card" style="--c:#8b5cf6">
      <div class="app-icon">&#127891;</div>
      <div class="app-title">Education &amp; E-Learning</div>
      <div class="app-desc">Auto-generates descriptions for diagrams, charts, and textbook illustrations, making educational content universally accessible regardless of student ability or language.</div>
    </div>
    <div class="app-card" style="--c:#f97316">
      <div class="app-icon">&#128272;</div>
      <div class="app-title">Security &amp; Surveillance</div>
      <div class="app-desc">CCTV systems that auto-caption footage enable natural-language search, dramatically cutting manual review time in security operations centers worldwide.</div>
    </div>
    <div class="app-card" style="--c:#06b6d4">
      <div class="app-icon">&#127760;</div>
      <div class="app-title">Multilingual Content Translation</div>
      <div class="app-desc">English captions can be auto-translated to 100+ languages, enabling global accessibility for visual content at scale with no additional human intervention needed.</div>
    </div>
  </div>

</main>

<footer>
  Built with <span>VGG16 + LSTM</span> &middot; Trained on <span>Flickr8k</span> &middot; Deep Learning Image Captioning Project
</footer>

<script>
const fileInput  = document.getElementById('fileInput');
const dropZone   = document.getElementById('dropZone');
const genBtn     = document.getElementById('genBtn');
const spinner    = document.getElementById('spinner');
const btnLabel   = document.getElementById('btnLabel');
const result     = document.getElementById('result');
const resImg     = document.getElementById('resImg');
const resCaption = document.getElementById('resCaption');
const resMeta    = document.getElementById('resMeta');
const btnCopy    = document.getElementById('btnCopy');
const btnSpeak   = document.getElementById('btnSpeak');
const toast      = document.getElementById('toast');

let file = null, caption = '';

dropZone.addEventListener('dragover',  e => { e.preventDefault(); dropZone.classList.add('drag-over'); });
dropZone.addEventListener('dragleave', ()  => dropZone.classList.remove('drag-over'));
dropZone.addEventListener('drop', e => {
  e.preventDefault(); dropZone.classList.remove('drag-over');
  if (e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]);
});
fileInput.addEventListener('change', () => { if (fileInput.files[0]) handleFile(fileInput.files[0]); });

function handleFile(f) {
  if (!f.type.startsWith('image/')) { showToast('Please select an image file.'); return; }
  if (f.size > 10 * 1024 * 1024)   { showToast('File too large — max 10 MB.');  return; }
  file = f; hideToast(); genBtn.disabled = false;
  const r = new FileReader();
  r.onload = e => {
    resImg.src = e.target.result;
    result.style.display = 'block';
    resCaption.textContent = '...';
    resMeta.textContent = '';
    btnSpeak.disabled = true;
  };
  r.readAsDataURL(f);
}

genBtn.addEventListener('click', async () => {
  if (!file) return;
  setLoading(true); hideToast(); speechSynthesis.cancel(); caption = ''; btnSpeak.disabled = true;
  const form = new FormData();
  form.append('image', file);
  try {
    const t0  = Date.now();
    const res = await fetch('/predict', { method: 'POST', body: form });
    const ms  = Date.now() - t0;
    if (!res.ok) { const e = await res.json(); showToast(e.error || 'Server error.'); setLoading(false); return; }
    const data = await res.json();
    caption = data.caption || '';
    resCaption.textContent = caption;
    resMeta.textContent = 'Inference: ' + (ms / 1000).toFixed(2) + 's';
    result.style.display = 'block';
    result.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    btnSpeak.disabled = !caption;
  } catch(e) {
    showToast('Network error — is the server running?');
  }
  setLoading(false);
});

btnCopy.addEventListener('click', () => {
  if (!caption) return;
  navigator.clipboard.writeText(caption).then(() => {
    btnCopy.textContent = 'Copied!';
    setTimeout(() => btnCopy.innerHTML = '&#128203; Copy', 2000);
  });
});

btnSpeak.addEventListener('click', () => {
  if (!caption || !('speechSynthesis' in window)) return;
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(caption);
  u.lang = 'en-US'; u.rate = 1;
  speechSynthesis.speak(u);
});

function setLoading(on) {
  genBtn.disabled = on;
  spinner.style.display = on ? 'block' : 'none';
  btnLabel.innerHTML = on ? 'Generating&hellip;' : '&#9889; Generate Caption';
}
function showToast(m) { toast.textContent = '⚠ ' + m; toast.style.display = 'block'; }
function hideToast()   { toast.style.display = 'none'; }
</script>
</body>
</html>"""


@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded."}), 400
    f = request.files["image"]
    if not f.filename:
        return jsonify({"error": "Empty file."}), 400
    try:
        img   = Image.open(io.BytesIO(f.read()))
        feats = extract_features(img)
        cap   = greedy_caption(feats) or "could not generate a caption for this image"
        return jsonify({"caption": cap})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"Open → http://127.0.0.1:{port}")
    app.run(host="0.0.0.0", port=port, debug=False)
