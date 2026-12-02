import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft, ifft, fftfreq

def configure_ieee_style():
    """Configures matplotlib for IEEE publication standards."""
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman'],
        'font.size': 10,
        'axes.labelsize': 10,
        'axes.titlesize': 10,        
        'xtick.labelsize': 8,
        'ytick.labelsize': 8,
        'legend.fontsize': 6,        
        'figure.dpi': 600,
        'savefig.dpi': 600,          
        
        # --- העובי החדש והמעודן ---
        'lines.linewidth': 0.6,      
        'axes.linewidth': 0.6,       
        'grid.linewidth': 0.5,       
        'lines.markersize': 3,       
        # ---------------------------
        
        # 'figure.figsize': (3.5, 2.6) # נשנה את הגודל באופן נקודתי עבור ה-Subplots
    })

configure_ieee_style()

c = 3e8                    # speed of light [m/s]
B = 2e6                    # signal bandwidth [Hz]
fs = 5 * B                 # sample rate [Hz]
T = 60e-6                  # pulse duration [s]
t = np.arange(0, T, 1 / fs)

FILENAME_lpf = 'simulation_results_lpf_considered.npz'
FILENAME_regular = 'simulation_results_871.npz'

def bandpass_filter(x, fs, f_low, f_high):
    """Brick-wall bandpass filter via FFT masking. Output is complex."""
    N = len(x)
    X = fft(x)
    freqs = fftfreq(N, 1 / fs)
    mask = (freqs >= f_low) & (freqs <= f_high)
    return ifft(X * mask)

def measure_occupied_band(x, fs, lo_frac=0.005, hi_frac=0.995, nfft=2**14):
    Nfft = max(nfft, int(2 ** np.ceil(np.log2(len(x)))))
    X = np.fft.fftshift(fft(x, Nfft))
    f = np.fft.fftshift(fftfreq(Nfft, 1 / fs))
    P = np.abs(X) ** 2
    P = P / np.sum(P)
    cum = np.cumsum(P)
    f_lo = f[np.searchsorted(cum, lo_frac)]
    f_hi = f[np.searchsorted(cum, hi_frac)]
    return 0.5 * (f_lo + f_hi), (f_hi - f_lo), f_lo, f_hi

def calculate_ambiguity_function(signal, fs, max_doppler, num_doppler_bins=101):
    N = len(signal)
    t_local = np.arange(N) / fs
    dopplers = np.linspace(-max_doppler, max_doppler, num_doppler_bins)

    delay_len = 2 * N - 1
    ambiguity_matrix = np.zeros((num_doppler_bins, delay_len), dtype=complex)

    for i, fd in enumerate(dopplers):
        doppler_shifted_signal = signal * np.exp(1j * 2 * np.pi * fd * t_local)
        ambiguity_matrix[i, :] = np.correlate(doppler_shifted_signal, signal, mode='full')

    ambiguity_matrix = np.abs(ambiguity_matrix)
    delays = (np.arange(delay_len) - (N - 1)) / fs
    return delays, dopplers, ambiguity_matrix

# --- פונקציה מעודכנת המקבלת אובייקט ax ואינה יוצרת Figure חדש ---
def plot_ambiguity_function_ax(ax, delays, dopplers, ambiguity_matrix, title="Ambiguity Function",
                               floor_db=-40, xlim=(-15, 15), ylim=(-20000, 20000)):
    norm = ambiguity_matrix / np.max(ambiguity_matrix)
    af_db = 20 * np.log10(norm + 1e-12)
    af_db = np.clip(af_db, floor_db, 0)

    X, Y = np.meshgrid(delays * 1e6, dopplers)
    cp = ax.contourf(X, Y, af_db, levels=50, cmap='jet', vmin=floor_db, vmax=0)

    ax.set_title(title)
    ax.set_xlabel(r'Delay [$\mu s$]')
    ax.set_ylabel('Doppler Shift [Hz]')
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.grid(True, alpha=0.3)
    
    return cp # החזרת הקונטור כדי לאפשר יצירת colorbar מחוץ לפונקציה


def main():
    k = B / T
    tx_chirp = np.exp(1j * np.pi * k * t ** 2)

    with np.load(FILENAME_regular) as data:
        tx_isac = data['s_nulled']
        tx_vouras = data['s_lin']
    with np.load(FILENAME_lpf) as data:
        tx_isac_lpf = data['s_nulled']
    print("Signals loaded.")

    MAX_DOPPLER = 50e3

    tx_chirp_f = bandpass_filter(tx_chirp, fs, 0, B)
    tx_isac_f = bandpass_filter(tx_isac, fs, 0, B)
    tx_isac_lpf_f = bandpass_filter(tx_isac_lpf, fs, 0, B)
    tx_vouras_f = bandpass_filter(tx_vouras, fs, 0, B)

    tx_chirp_f = tx_chirp_f / np.sqrt(np.mean(np.abs(tx_chirp_f) ** 2))
    tx_isac_f = tx_isac_f / np.sqrt(np.mean(np.abs(tx_isac_f) ** 2))
    tx_isac_lpf_f = tx_isac_lpf_f / np.sqrt(np.mean(np.abs(tx_isac_lpf_f) ** 2))
    tx_vouras_f = tx_vouras_f / np.sqrt(np.mean(np.abs(tx_vouras_f) ** 2))

    print("\n" + "=" * 55)
    print("Calculating Ambiguity Functions...")
    print("=" * 55)

    delays_c, dopplers_c, af_chirp = calculate_ambiguity_function(tx_chirp_f, fs, max_doppler=MAX_DOPPLER)
    delays_i, dopplers_i, af_isac = calculate_ambiguity_function(tx_isac_f, fs, max_doppler=MAX_DOPPLER)
    delays_i_lpf, dopplers_i_lpf, af_isac_lpf = calculate_ambiguity_function(tx_isac_lpf_f, fs, max_doppler=MAX_DOPPLER)
    delays_v, dopplers_v, af_vouras = calculate_ambiguity_function(tx_vouras_f, fs, max_doppler=MAX_DOPPLER)

    # --- יצירת תמונה אחת עם 4 תתי-גרפים (2x2) ---
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 5.5))
    axes = axes.flatten()

    data_to_plot = [
        (delays_c, dopplers_c, af_chirp, "LFM", "(a)"),
        (delays_v, dopplers_v, af_vouras, "Vouras", "(b)"),
        (delays_i, dopplers_i, af_isac, "Proposed #871", "(c)"),
        (delays_i_lpf, dopplers_i_lpf, af_isac_lpf, "Proposed #871 LPF Considered", "(d)"),
    ]

    for i, (delays, dopplers, af, title, label) in enumerate(data_to_plot):
        ax = axes[i]
        cp = plot_ambiguity_function_ax(ax, delays, dopplers, af, title=title)
        
        # מחקנו מפה את יצירת ה-colorbar האישי!

        # הוספת תווית מרכזית בתחתית ה-subfigure (8pt Times New Roman) כפי שנדרש
        ax.text(0.5, -0.3, label, transform=ax.transAxes, 
                fontsize=8, fontfamily='serif', ha='center', va='center')

    # --- הוספת Colorbar אחד משותף (Shared Colorbar) ---
    # ה-colorbar משתמש באובייקט 'cp' האחרון שצויר, ומתמקם ליד כל רשימת הצירים
    plt.tight_layout(rect=[0, 0, 0.88, 1])

    # 2. יוצרים "ציר" (Axes) ייעודי עבור ה-Colorbar במיקום אבסולוטי (על השטח הריק)
    # [מיקום_אופקי, מיקום_אנכי, רוחב, גובה]
    cbar_ax = fig.add_axes([0.90, 0.15, 0.02, 0.7])
    
    # 3. מציירים את ה-Colorbar בתוך הציר הייעודי
    cbar = fig.colorbar(cp, cax=cbar_ax)
    cbar.set_label('Normalized Magnitude [dB]', fontsize=8)

    plt.savefig('combined_plot.png', bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    main()