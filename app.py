import streamlit as st
import cv2
import numpy as np
import pandas as pd


st.set_page_config(page_title="Image Restoration & Noise Removal", layout="wide")
st.markdown("""
<style>
   
    .stApp {
        background: radial-gradient(circle at top left, #132238 0%, #0B1320 55%, #070C14 100%);
        color: #E2E8F0;
    }
    
    [data-testid="stSidebar"] {
        background: rgba(15, 27, 46, 0.92);
        border-right: 1px solid rgba(56, 189, 248, 0.18);
    }
    
    [data-testid="stImage"] {
        background: rgba(19, 34, 56, 0.85);
        padding: 10px;
        border-radius: 16px;
        border: 1px solid rgba(56, 189, 248, 0.22);
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.35);
    }
   
    .stDownloadButton button {
        background: linear-gradient(90deg, #0284C7, #0EA5E9);
        color: #FFFFFF !important;
        border: none;
        border-radius: 10px;
        font-weight: 600;
    }
    h1, h2, h3 {
        color: #F8FAFC !important;
    }
    p, label, .stMarkdown {
        color: #CBD5E1 !important;
    }
</style>
""", unsafe_allow_html=True)
st.title(" Image Restoration in the Presence of Noise Only")
st.markdown(" **PSNR**.")

# ==========================================
# Noise Generation
# ==========================================
def add_gaussian_noise(image, mean=0, sigma=25):
    gauss = np.random.normal(mean, sigma, image.shape).astype(np.float32)
    noisy = np.clip(image.astype(np.float32) + gauss, 0, 255).astype(np.uint8)
    return noisy

def add_salt_and_pepper_noise(image, prob=0.05):
    noisy = np.copy(image)
    rand = np.random.rand(*image.shape[:2])
    noisy[rand < (prob / 2)] = 255
    noisy[(rand >= (prob / 2)) & (rand < prob)] = 0
    return noisy

def add_speckle_noise(image, var=0.04):
    gauss = np.random.randn(*image.shape) * np.sqrt(var)
    noisy = image + image * gauss
    return np.clip(noisy, 0, 255).astype(np.uint8)

# ==========================================
#  (Restoration Techniques)
# ==========================================
def apply_mean_filter(image, ksize):
    return cv2.blur(image, (ksize, ksize))

def apply_median_filter(image, ksize):
    return cv2.medianBlur(image, ksize)

def apply_gaussian_filter(image, ksize):
    return cv2.GaussianBlur(image, (ksize, ksize), 0)

def apply_histogram_equalization(image):
    if len(image.shape) == 2:
        return cv2.equalizeHist(image)
    else:
        ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
        ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
        return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)

def calculate_psnr(original, processed):
    if np.array_equal(original, processed):
        return float('inf')
    mse = np.mean((original.astype(np.float64) - processed.astype(np.float64)) ** 2)
    if mse == 0:
        return float('inf')
    return round(20 * np.log10(255.0 / np.sqrt(mse)), 2)
# ==========================================
#  (Controls)
# ==========================================
st.sidebar.header("⚙ Experiment settings")

uploaded_file = st.sidebar.file_uploader("1. Upload the original image", type=["jpg", "jpeg", "png", "bmp"])
color_mode = st.sidebar.radio("2. Color system ", ["Grayscale (Gray)", "RGB (colored)"])
noise_type = st.sidebar.selectbox(
    "3.  Noise Type ",
    ["Gaussian Noise", "Salt & Pepper Noise", "Speckle Noise"]
)

if noise_type == "Gaussian Noise":
    sigma = st.sidebar.slider(" (Sigma)", 5, 100, 25)
elif noise_type == "Salt & Pepper Noise":
    prob = st.sidebar.slider(" (Probability)", 0.01, 0.30, 0.05, step=0.01)
else:
    var = st.sidebar.slider(" (Variance)", 0.01, 0.30, 0.05, step=0.01)

ksize = st.sidebar.select_slider("4. (Kernel Size)", options=[3, 5, 7, 9, 11], value=3)

# ==========================================
# results
# ==========================================
if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if color_mode == "Grayscale (Gray)":
        original = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    else:
        original = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    np.random.seed(42)
    if noise_type == "Gaussian Noise":
        noisy = add_gaussian_noise(original, sigma=sigma)
    elif noise_type == "Salt & Pepper Noise":
        noisy = add_salt_and_pepper_noise(original, prob=prob)
    else:
        noisy = add_speckle_noise(original, var=var)

    restored_mean = apply_mean_filter(noisy, ksize)
    restored_median = apply_median_filter(noisy, ksize)
    restored_gaussian = apply_gaussian_filter(noisy, ksize)
    restored_hist_eq = apply_histogram_equalization(noisy)

    psnr_noisy = calculate_psnr(original, noisy)
    psnr_mean = calculate_psnr(original, restored_mean)
    psnr_median = calculate_psnr(original, restored_median)
    psnr_gaussian = calculate_psnr(original, restored_gaussian)
    psnr_hist_eq = calculate_psnr(original, restored_hist_eq)

    st.subheader("The original and the blurred image")
    col1, col2 = st.columns(2)
    with col1:
        st.image(original, caption="Original Image ", use_container_width=True)
    with col2:
        st.image(noisy, caption=f"Noisy Image ({noise_type}) | PSNR: {psnr_noisy} dB", use_container_width=True)

    st.divider()
    st.subheader("2️ (Restored Images)")
    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.image(restored_mean, caption=f"Mean Filter\nPSNR: {psnr_mean} dB", use_container_width=True)
    with c2:
        st.image(restored_median, caption=f"Median Filter\nPSNR: {psnr_median} dB", use_container_width=True)
    with c3:
        st.image(restored_gaussian, caption=f"Gaussian Filter\nPSNR: {psnr_gaussian} dB", use_container_width=True)
    with c4:
        st.image(restored_hist_eq, caption=f"Histogram Equalization\nPSNR: {psnr_hist_eq} dB", use_container_width=True)

    st.divider()
    st.subheader("3️ Comparing values PSNR (The highest is the best)")
    results_df = pd.DataFrame({
        "Technique": [
            "Noisy Image (Baseline)",
            "Mean Filter",
            "Median Filter",
            "Gaussian Filter",
            "Histogram Equalization"
        ],
        "PSNR (dB)": [psnr_noisy, psnr_mean, psnr_median, psnr_gaussian, psnr_hist_eq]
    })

    col_table, col_chart = st.columns([1, 1.5])
    with col_table:
        st.dataframe(results_df, use_container_width=True, hide_index=True)
        best_tech = results_df.iloc[1:].sort_values(by="PSNR (dB)", ascending=False).iloc[0]
        st.success(f" : **{best_tech['Technique']}{best_tech['PSNR (dB)']} dB**")

    with col_chart:
        st.bar_chart(results_df.set_index("Technique"))

    st.divider()
    st.subheader("4 Upload result images (Deliverables)")
    d1, d2, d3, d4, d5 = st.columns(5)

    def convert_to_bytes(img):
        if len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        _, buf = cv2.imencode(".png", img)
        return buf.tobytes()

    d1.download_button(" Noisy", convert_to_bytes(noisy), f"noisy_{noise_type}.png", "image/png")
    d2.download_button(" Mean", convert_to_bytes(restored_mean), "restored_mean.png", "image/png")
    d3.download_button(" Median", convert_to_bytes(restored_median), "restored_median.png", "image/png")
    d4.download_button("Gaussian", convert_to_bytes(restored_gaussian), "restored_gaussian.png", "image/png")
    d5.download_button(" Hist Eq", convert_to_bytes(restored_hist_eq), "restored_hist_eq.png", "image/png")

else:
    st.info("Start by uploading an image from the side menu to view results and comparisons.")
