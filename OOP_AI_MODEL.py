import os
import io
import numpy as np
import spectral.io.envi as envi

#"""
import sys
import logging
# 1. منع رسائل C++ والـ OneDNN (زي رسائل البروسيسور)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# 2. منع رسائل مكتبة absl (هي دي سبب الرسالة اللي بتظهرلك)
import absl.logging
absl.logging.set_verbosity(absl.logging.ERROR)

# 3. منع رسائل Python Logging العادية
logging.getLogger('tensorflow').setLevel(logging.ERROR)
logging.getLogger('absl').setLevel(logging.ERROR)


#"""


from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from PIL import Image
from scipy.interpolate import interp1d

class payload:
    def __init__(self):
        self.base_dir = "output_cube3" 
        self.cube_hdr = os.path.join(self.base_dir, "cube_test_2.hdr")
        self.cube_img = os.path.join(self.base_dir, "cube_test_2.img")
        self.model_path = "ai_model.h5"
        self.refs_path = "references_master.npy"
        self.output_bmp = "AI_Output.bmp"
        
        # Model Parameters
        self.model_wavelengths = np.arange(480, 891, 10)
        self.classes = ['Ilmenite', 'Olivine', 'Pyroxene', 'Unknown']
        self.colors = ['#D32F2F', "#29DB32", "#A14FC4", '#212121']
        
        # Thresholds
        self.cnn_threshold = 0.95
        self.sam_threshold = 0.40

        # Resources placeholders
        self.model = None
        self.refs = None
        
        # Load resources immediately
        self._load_resources()

    def _load_resources(self):
        try:
            if os.path.exists(self.model_path):
                self.model = load_model(self.model_path)
            
            if os.path.exists(self.refs_path):
                self.refs = np.load(self.refs_path, allow_pickle=True).item()
        except:
            pass

    def _spectral_angle_mapper(self, v1, v2):
        try:
            v1 = v1.flatten()
            v2 = v2.flatten()
            nom = np.dot(v1, v2)
            denom = np.linalg.norm(v1) * np.linalg.norm(v2)
            return np.arccos(np.clip(nom / (denom + 1e-8), -1.0, 1.0))
        except:
            return 1.57

    def _resample_cube(self, cube_obj):
        try:
            source_wavs = np.array([float(w) for w in cube_obj.metadata['wavelength']])
            if source_wavs.max() < 100: source_wavs *= 1000
            
            data = cube_obj.load()
            rows, cols, bands = data.shape
            X_raw = data.reshape(-1, bands)

            resampler = interp1d(source_wavs, X_raw, kind='linear', axis=1, bounds_error=False, fill_value="extrapolate")
            X_resampled = resampler(self.model_wavelengths)
            
            return X_resampled, (rows, cols)
        except:
            return None, None

    def generate_report(self):
        try:
            if not os.path.exists(self.cube_hdr):
                return

            # 1. Open & Process Cube
            cube_obj = envi.open(self.cube_hdr, self.cube_img)
            X_resampled, shape = self._resample_cube(cube_obj)
            
            if X_resampled is None: return
            rows, cols = shape

            # 2. Normalization
            X_min = X_resampled.min(axis=1, keepdims=True)
            X_max = X_resampled.max(axis=1, keepdims=True)
            X_norm = (X_resampled - X_min) / (X_max - X_min + 1e-8)
            X_input = X_norm.reshape(-1, len(self.model_wavelengths), 1)

            # 3. Prediction
            if self.model is None:
                return
            
            preds_prob = self.model.predict(X_input, verbose=0) # verbose=0 silences TF

            # 4. Filtering Logic
            final_map_flat = []
            unknown_idx = 3
            
            for i in range(len(preds_prob)):
                prob = np.max(preds_prob[i])
                idx = np.argmax(preds_prob[i])
                name = self.classes[idx].lower()
                
                if prob < self.cnn_threshold:
                    final_map_flat.append(unknown_idx)
                elif self.refs and name in self.refs and \
                     self._spectral_angle_mapper(X_norm[i], self.refs[name]) > self.sam_threshold:
                    final_map_flat.append(unknown_idx)
                else:
                    final_map_flat.append(idx)

            final_map = np.array(final_map_flat).reshape(rows, cols)

            # 5. Visualization & Saving
            self._save_dashboard_bmp(X_norm, final_map, rows, cols)

        except:
            pass

    def _save_dashboard_bmp(self, X_norm, final_map, rows, cols):
        try:
            my_dpi = 100
            target_w, target_h = 2592, 1944
            
            fig = plt.figure(figsize=(target_w/my_dpi, target_h/my_dpi), dpi=my_dpi)
            gs = gridspec.GridSpec(2, 2, height_ratios=[1.6, 1], wspace=0.05, hspace=0.15)

            # A. False RGB
            ax1 = plt.subplot(gs[0, 0])
            bands = len(self.model_wavelengths)
            r, g, b = int(bands*0.85), int(bands*0.5), int(bands*0.1)
            X_cube = X_norm.reshape(rows, cols, bands)
            rgb = np.dstack((X_cube[:,:,r], X_cube[:,:,g], X_cube[:,:,b]))
            ax1.imshow(rgb)
            ax1.set_title("1. HSI Data (False RGB)", fontsize=28, fontweight='bold', pad=15)
            ax1.axis('off')

            # B. Map
            ax2 = plt.subplot(gs[0, 1])
            cmap = ListedColormap(self.colors)
            ax2.imshow(final_map, cmap=cmap, vmin=0, vmax=3, interpolation='nearest')
            ax2.set_title("2. Mineral Map", fontsize=28, fontweight='bold', pad=15)
            ax2.axis('off')

            # C. Composition
            ax3 = plt.subplot(gs[1, 0])
            u, c = np.unique(final_map, return_counts=True)
            counts = dict(zip(u, c))
            p_d, p_l, p_c = [], [], []
            for i in range(4):
                if i in counts and counts[i] > 0:
                    p_d.append(counts[i]); p_l.append(self.classes[i]); p_c.append(self.colors[i])
            if p_d:
                wedges, texts, autotexts = ax3.pie(p_d, labels=p_l, colors=p_c, autopct='%1.1f%%', 
                                                textprops={'fontsize': 22, 'weight': 'bold'})
                for at in autotexts: at.set_color('white'); at.set_fontsize(20)
            ax3.set_title("3. Composition %", fontsize=28, fontweight='bold', pad=15)

            # D. Legend
            ax4 = plt.subplot(gs[1, 1]); ax4.axis('off')
            patches = [mpatches.Patch(color=self.colors[i], label=self.classes[i]) for i in range(4)]
            ax4.legend(handles=patches, loc='center', fontsize=32, title="Key", title_fontsize=36)

            plt.suptitle("Universal AI Mineralogy Report", fontsize=48, fontweight='bold', y=0.96)

            # Saving
            buf = io.BytesIO()
            plt.savefig(buf, format='png', dpi=my_dpi, facecolor='white')
            buf.seek(0)
            img = Image.open(buf).resize((target_w, target_h), Image.Resampling.LANCZOS)
            img = img.convert("RGB") 
            img.save(self.output_bmp, "BMP")
            buf.close()
            plt.close()
            
        except:
            pass

# =========================================================
# Execution
# =========================================================
if __name__ == "__main__":
    analyzer = payload()
    analyzer.generate_report()