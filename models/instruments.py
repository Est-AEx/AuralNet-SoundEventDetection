# Definiciones puras (sin torch) de instrumentos, capacidades y parametros de audio.
# Importado por models/, scripts/ y el notebook.

INSTRUMENTS = {
    "bass": dict(
        strings=4, frets=24, tuning=[28, 33, 38, 43],          # E1 A1 D2 G2 (cuerda 1 = la mas grave)
        pluck=["FS", "PK", "MU", "SP", "ST"],
        expr=["NO", "HA", "DN", "BE", "VI", "SL"],
        polyphonic=False,
    ),
    "guitar": dict(
        strings=6, frets=24, tuning=[40, 45, 50, 55, 59, 64],  # E2 A2 D3 G3 B3 E4 (cuerda 1 = la mas grave)
        pluck=["FS", "PK", "MU"],
        expr=["BE", "DN", "FL", "HA", "NO", "SL", "ST", "TR", "VI"],
        polyphonic=True,
    ),
}

SIZES = {
    "atom": dict(width=8, blocks=1),
    "nano": dict(width=16, blocks=2),
    "tiny": dict(width=32, blocks=3),
    "base": dict(width=64, blocks=4),
    "wide": dict(width=128, blocks=5),
}
FAMILIES = ("raw1d", "cnn2d", "hybrid")

# 44.1 kHz (calidad CD). hop 882 muestras = 20 ms = 50 frames/s.
# Frontend log-CQT: 12 bins por octava (resolucion de 1 semitono), La4 = 440 Hz,
# desde C1 (32.70 Hz, MIDI 24, bajo el E1 del bajo) a lo largo de 7 octavas (84 bins, hasta ~3.95 kHz).
AUDIO_DEFAULTS = dict(
    sample_rate=44100, window_s=2.5, hop_length=882,
    cqt_bins_per_octave=12, cqt_n_bins=84, cqt_fmin=32.70319566257483, cqt_a4=440.0,
)


def n_positions(instrument):
    i = INSTRUMENTS[instrument]
    return i["strings"] * (i["frets"] + 1)


def class_index(instrument, string, fret):
    """string en 1..S, fret en 0..F -> indice de clase 0..C-1 (posicion cuerda/traste)."""
    i = INSTRUMENTS[instrument]
    return (string - 1) * (i["frets"] + 1) + fret


def class_to_sf(instrument, c):
    i = INSTRUMENTS[instrument]
    return c // (i["frets"] + 1) + 1, c % (i["frets"] + 1)


def class_to_pitch(instrument, c):
    s, f = class_to_sf(instrument, c)
    return INSTRUMENTS[instrument]["tuning"][s - 1] + f
