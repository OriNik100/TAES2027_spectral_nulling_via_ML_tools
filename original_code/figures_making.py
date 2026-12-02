import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import correlate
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
        
        'figure.figsize': (3.5, 2.6)
    })
configure_ieee_style()


def bandpass_filter(x, fs, f_low, f_high):
    """Brick-wall bandpass filter via FFT masking. Output is complex."""
    N = len(x)
    X = fft(x)
    freqs = fftfreq(N, 1 / fs)
    mask = (freqs >= f_low) & (freqs <= f_high)
    return ifft(X * mask)

def calculate_mf_pslr_islr_numpy(signal, B, Fs, db=False):
    # Calculate the matched filter (auto-correlation)
    matched_filter = np.conj(signal[::-1])
    conv_len = len(signal) + len(matched_filter) - 1
    
    # Perform linear convolution via the frequency domain
    mf = np.fft.ifft(np.fft.fft(signal, n=conv_len) * np.fft.fft(matched_filter, n=conv_len))
    
    mf_abs = np.abs(mf)
    mf_db = 20 * np.log10(mf_abs + 1e-80)
    
    # Find the peak location dynamically and safely
    center_idx = np.argmax(mf_abs)
    
    # Dynamic search for nulls (first local minimum) left and right of the peak
    left_idx = center_idx
    while left_idx > 0 and mf_abs[left_idx - 1] <= mf_abs[left_idx]:
        left_idx -= 1
        
    right_idx = center_idx
    while right_idx < len(mf_abs) - 1 and mf_abs[right_idx + 1] <= mf_abs[right_idx]:
        right_idx += 1
        
    # Calculate minimum theoretical width in case of signals without clear nulls
    main_lobe_width_seconds = 2 / B
    margin_samples = int((main_lobe_width_seconds / 2) * Fs)
    
    # Take the maximum between the dynamic width found and the basic theoretical width
    start_idx = min(left_idx, max(0, center_idx - margin_samples))
    end_idx = max(right_idx + 1, min(len(mf_abs), center_idx + margin_samples + 1))
    
    # Split into regions (linear values only, DB calculated later if needed)
    main_lobe_linear = mf_abs[start_idx:end_idx]
    left_side_linear = mf_abs[:start_idx]
    right_side_linear = mf_abs[end_idx:]
    sidelobes_linear = np.concatenate((left_side_linear, right_side_linear))
    
    # Calculate energies using sum of squares (standard for discrete signals)
    main_lobe_energy = np.sum(main_lobe_linear ** 2)
    sidelobe_energy = np.sum(sidelobes_linear ** 2)
    
    # Find maximum values safely
    max_mainlobe_linear = np.max(main_lobe_linear)
    max_sidelobe_linear = np.max(sidelobes_linear) if len(sidelobes_linear) > 0 else 0.0
    
    if db:
        # Work directly with logarithmic values
        max_left_db = np.max(mf_db[:start_idx]) if len(left_side_linear) > 0 else -np.inf
        max_right_db = np.max(mf_db[end_idx:]) if len(right_side_linear) > 0 else -np.inf
        max_sidelobe_db = max(max_left_db, max_right_db)
        
        max_mainlobe_db = np.max(mf_db[start_idx:end_idx])
        
        pslr = max_sidelobe_db - max_mainlobe_db
        islr = 10 * np.log10(sidelobe_energy / (main_lobe_energy + 1e-80))
    else:
        # Linear power ratio calculation
        pslr = (max_sidelobe_linear / (max_mainlobe_linear + 1e-80)) ** 2
        islr = sidelobe_energy / (main_lobe_energy + 1e-80)
        
    return mf_db, pslr, islr

# --- הגדרת פרמטרים ---
T = 60e-6           
B = 2e6             
Fs = 5 * B          
N = int(np.round(T * Fs)) 

t = np.linspace(0, T, N, endpoint=False)
b_slope = B / T
psi = 2 * np.pi * (b_slope / 2) * t**2
s_base = np.exp(1j * psi)

files_info = [
    {'name': 'simulation_results_lpf_considered.npz', 'label': 'Opt. 871', 'color': 'red'},
    #{'name': 'simulation_results_1259.npz', 'label': 'Opt. 1259', 'color': 'green'}
]

lags = np.arange(-N + 1, N) / Fs

# --- פונקציות חישוב וציור ---
def plot_psd(ax, s, label, color, linestyle='-', N_fft=2**16):
    S = np.fft.fftshift(np.fft.fft(s, n=N_fft))
    S_mag = np.abs(S)
    S_norm = S_mag / np.max(S_mag) 
    S_db = 20 * np.log10(S_norm + 1e-10)
    freqs_padded = np.fft.fftshift(np.fft.fftfreq(N_fft, d=1/Fs))
    ax.plot(freqs_padded / 1e6, S_db, label=label, color=color, linestyle=linestyle)

def plot_mf(ax, s, label, color, linestyle='-'):
    mf = correlate(s, s, mode='full')
    mf_db = 20 * np.log10(np.abs(mf) + 1e-10)
    # נרמול האוטוקורלציה ל-0dB בשיא (כדי שיהיה נוח להשוות בין האותות)
    mf_db_normalized = mf_db - np.max(mf_db)
    ax.plot(lags * 1e6, mf_db_normalized, label=label, color=color, linestyle=linestyle)

# --- הכנת גרפים כלליים (לאותות לפני סינון) ---
fig_phase, ax_phase = plt.subplots()
fig_psd, ax_psd = plt.subplots()
fig_mf_unfiltered, ax_mf_unfiltered = plt.subplots()

# --- מילון לאחסון כל האותות לטובת הסינון והאוטוקורלציה בהמשך ---
all_signals = {}

# 1. Base Chirp
all_signals['Base Chirp'] = {'signal': s_base, 'color': 'blue', 'linestyle': '-'}
ax_phase.plot(t * 1e6, np.zeros_like(t), label='Base Chirp', color='blue', linestyle='-', zorder=4)
plot_psd(ax_psd, s_base, 'Base Chirp', 'blue', linestyle='-')
plot_mf(ax_mf_unfiltered, s_base, 'Base Chirp', 'blue', linestyle='-')

# 2. Linear Signal
try:
    data_ref = np.load(files_info[0]['name'])
    s_lin = data_ref['s_lin']
    all_signals['Linear (Vouras)'] = {'signal': s_lin, 'color': 'black', 'linestyle': '--'}
    
    phase_lin = np.unwrap(np.angle(s_lin / s_base))
    ax_phase.plot(t * 1e6, phase_lin, label='Linear', color='black', linestyle='--', zorder=3, alpha=0.7)
    plot_psd(ax_psd, s_lin, 'Linear', 'black', '--')
    plot_mf(ax_mf_unfiltered, s_lin, 'Linear', 'black', '--')
    
    fig_sig_lin, ax_sig_lin = plt.subplots()
    ax_sig_lin.plot(t * 1e6, np.real(s_lin), label='Real', color='#1f77b4', linestyle='-')
    ax_sig_lin.plot(t * 1e6, np.imag(s_lin), label='Imag', color='#ff7f0e', linestyle='-')
    ax_sig_lin.set_title('Linear Signal (Time Domain)') 
    ax_sig_lin.set_xlabel(r'Time ($\mu$s)')
    ax_sig_lin.set_ylabel('Amplitude (a.u.)')
    ax_sig_lin.grid(True, linestyle=':', alpha=0.6)
    ax_sig_lin.legend(loc='upper right')
    fig_sig_lin.tight_layout(pad=0.5)
    fig_sig_lin.savefig('fig_linear_signal.png', format='png', bbox_inches='tight')
except FileNotFoundError:
    print("Warning: Reference file not found for linear signal.")

# 3. Optimized Signals
for i, info in enumerate(files_info):
    try:
        data = np.load(info['name'])
        s_nulled = data['s_nulled']
        label = info['label']
        c = info['color']
        
        all_signals[label] = {'signal': s_nulled, 'color': c, 'linestyle': '-'}
        
        fig_sig, ax_sig = plt.subplots()
        fig_sig.subplots_adjust(top=0.9)
        ax_sig.plot(t * 1e6, np.real(s_nulled), label='Real', color='#1f77b4', linestyle='-')
        ax_sig.plot(t * 1e6, np.imag(s_nulled), label='Imag', color='#ff7f0e', linestyle='-')
        ax_sig.set_title(f'Optimized Signal: {label}') 
        ax_sig.set_xlabel(r'Time ($\mu$s)')
        ax_sig.set_ylabel('Amplitude (a.u.)')
        ax_sig.grid(True, linestyle=':', alpha=0.6)
        ax_sig.legend(loc='upper right')
        fig_sig.tight_layout(pad=0.5)
        fig_sig.savefig(f'fig_opt_signal{i+1}.png', format='png', bbox_inches='tight')
        
        phase_nulled = np.unwrap(np.angle(s_nulled / s_base))
        ax_phase.plot(t * 1e6, phase_nulled, label=label, color=c, linestyle='-', alpha=0.9)
        plot_psd(ax_psd, s_nulled, label, c)
        plot_mf(ax_mf_unfiltered, s_nulled, label, c)
    except FileNotFoundError:
        print(f"Warning: File {info['name']} not found.")

# --- שמירת הגרפים הכלליים (לפני סינון) ---
ax_phase.set_xlabel(r'Time ($\mu$s)')
ax_phase.set_ylabel('Phase Deviation (rad)')
ax_phase.grid(True, linestyle=':', alpha=0.6)
ax_phase.legend(loc='best')
fig_phase.tight_layout(pad=0.5)
fig_phase.savefig('fig_phase_deviation.png', format='png', bbox_inches='tight')

ax_psd.set_xlabel('Frequency (MHz)')
ax_psd.set_ylabel('Normalized Magnitude (dB)')
ax_psd.set_xlim([-4, 4]) 
ax_psd.grid(True, linestyle=':', alpha=0.6)
ax_psd.legend(loc='lower right')
fig_psd.tight_layout(pad=0.5)
fig_psd.savefig('fig_psd_lpf_considered.png', format='png', bbox_inches='tight')

ax_mf_unfiltered.set_xlabel(r'Time Delay ($\mu$s)')
ax_mf_unfiltered.set_ylabel('Magnitude (dB)')
ax_mf_unfiltered.set_ylim([-60, 5]) 
ax_mf_unfiltered.grid(True, linestyle=':', alpha=0.6)
ax_mf_unfiltered.legend(loc='lower right')
fig_mf_unfiltered.tight_layout(pad=0.5)
fig_mf_unfiltered.savefig('fig_matched_filter_unfiltered.png', format='png', bbox_inches='tight')


# ==============================================================================
# סינון האותות (LPF) וחישוב הביצועים - עבור *כל* האותות באופן אחיד
# ==============================================================================

# יצירת גרף חדש המיועד רק לאוטוקורלציה של האותות לאחר סינון
fig_mf_filtered, ax_mf_filtered = plt.subplots()

print("\n" + "=" * 55)
print(f"{'Waveform (Filtered)':<20} | {'PSLR (dB)':<12} | {'ISLR (dB)':<12}")
print("-" * 55)

for label, props in all_signals.items():
    # העברת האות דרך המסנן
    s_filtered = bandpass_filter(props['signal'], Fs, 0, B)
    
    # ציור האוטוקורלציה (Matched Filter) של האות המסונן
    plot_mf(ax_mf_filtered, s_filtered, label, props['color'], props['linestyle'])
    
    # חישוב המדדים
    _, pslr, islr = calculate_mf_pslr_islr_numpy(s_filtered, B, Fs, db=True)
    
    # הדפסה לטבלה בצורה מסודרת
    print(f"{label:<20} | {pslr:>12.2f} | {islr:>12.2f}")

print("=" * 55 + "\n")

# עיצוב ושמירת גרף האוטוקורלציה של האותות המסוננים
ax_mf_filtered.set_xlabel(r'Time Delay ($\mu$s)')
ax_mf_filtered.set_ylabel('Normalized Magnitude (dB)')
ax_mf_filtered.set_xlim(-10,10)
ax_mf_filtered.set_ylim([-60, 5]) 
ax_mf_filtered.grid(True, linestyle=':', alpha=0.6)
ax_mf_filtered.legend(loc='lower right')
fig_mf_filtered.tight_layout(pad=0.5)
fig_mf_filtered.savefig('fig_matched_filter_filtered.png', format='png', bbox_inches='tight')

plt.show()