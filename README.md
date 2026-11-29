BITÁCORA DEL PROYECTO AURALNET
Historial de cambios, estado actual y rumbo del proyecto

1. ORIGEN DEL PROYECTO: DETECCIÓN DE EVENTOS SONOROS (SED)

El proyecto nació con el nombre YOHO (You Only Hear Once), con el objetivo de adaptar la arquitectura YOLO (diseñada para visión por computadora) al dominio acústico. La idea central era convertir audio en mel-espectrogramas (representaciones tiempo-frecuencia) y tratarlos como imágenes para detectar eventos sonoros (clase + localización tiempo-frecuencia) en una sola pasada.

Se trabajó con el dataset DataSED, que contiene 703 archivos de audio con paisajes sonoros urbanos y anotaciones monofónicas y polifónicas de 22 clases (Birds, Train, Voices, Vehicle pass-by, etc.).

Fases completadas en esta etapa:

Preparación de datos: Pipeline que convertía audios en espectrogramas RGB de 3 canales (lineal, logarítmico y CQT). Se definieron ventanas de 24 s con solapamiento de 5 s, FFT de 2048, y se generaron etiquetas en formato YOLO.

Experimentación con YOLO: Se compararon tres configuraciones: baseline 1 canal (YOLO11n), RGB con channels:1 (YOLO26n) y RGB puro (YOLO26n). El modelo RGB puro obtuvo el mejor rendimiento: mAP@0.5 de 0.772 y Recall de 0.742, superando claramente al baseline (0.697 y 0.649).

Análisis de métricas: Se generaron y analizaron curvas de entrenamiento (loss, F1, precisión, recall, mAP) y matrices de confusión. Se identificaron clases con excelente rendimiento (Glass breaking: 0.96, Sirens: 0.97) y clases problemáticas (Jet aircrafts: 0.58, Vehicle idling: 0.41). Se detectó una confusión crítica entre "Vehicle idling" y "Vehicle pass-by", atribuible a la falta de captura de información temporal (efecto Doppler).

Herramienta de validación cualitativa: Se desarrolló un notebook que extraía y explicaba todas las gráficas generadas, además de una función de inferencia que permitía comparar Ground Truth vs. Predicciones sobre cualquier imagen del dataset.

Limitaciones identificadas: El análisis de las matrices de confusión reveló limitaciones inherentes a la arquitectura de visión (confusión entre clases acústicamente similares, sesgo del background), lo que motivó la transición hacia una arquitectura propia.

2. TRANSICIÓN: DE YOLO A UNA CNN 1D PROPIA (AURALNET)

Tras presentar los resultados a la profesora y sus asesores, se recibió una retroalimentación clave: sería mejor crear una red neuronal convolucional propia adaptada al tipo de datos (espectrogramas), en lugar de adaptar una arquitectura de visión (YOLO) que fue diseñada para imágenes naturales. Se argumentó que, dado que los datos son esencialmente representaciones tiempo-frecuencia, una red convolucional de 1 dimensión (1D-CNN) podría ser más eficiente y natural.

Se decidió abandonar YOLO y partir desde cero con AuralNet, una arquitectura propia. Se exploraron dos caminos:

Camino A: Crear una arquitectura propia desde cero (1D-CNN o 2D-CNN específica).

Camino B: Modificar YOLO para el tipo de datos (cambiar backbone, añadir módulos temporales).

Se optó por el Camino A, con una CNN 1D que procesa directamente la señal de audio (o el espectrograma aplanado) y devuelve una secuencia de etiquetas por frame.

Diseño inicial de AuralNet (SED):

Entrada: audio crudo 1D (48 kHz, ventanas de 10 s con hop de 5 s).

Arquitectura: 4 bloques convolucionales 1D con BatchNorm, ReLU y MaxPool, seguidos de AdaptiveAvgPool y un clasificador 1x1 con sigmoide.

Salida: matriz multi-hot (frames × clases) con probabilidades independientes.

Pérdida: BCE (Binary Cross-Entropy) con pos_weight para manejar el desbalanceo.

Métricas: F1, precisión, recall a nivel de frame.

Análisis del dataset DataSED con AuralNet:

Se realizó un análisis completo de la distribución de clases en los 11,232 segmentos generados. Los resultados mostraron que el desbalanceo no era extremo (background: 21.37%, Horn: 0.58%), pero sí suficiente para justificar el uso de pos_weight. Se identificaron clases raras (Horn, Glass breaking) que requerirían data augmentation (ruido de colores).

Herramientas desarrolladas:

config.py con rutas, parámetros de audio, modelo y entrenamiento.

src/dataset.py con la clase SoundEventDataset (carga segmentos, genera etiquetas multi-hot, marca frames vacíos como background).

src/train.py con el bucle de entrenamiento, barra de progreso (tqdm) y guardado de checkpoints.

src/check_dataset.py, src/check_model.py, src/analizar_distribucion.py para validación.

Notebook de exploración con Plotly interactivo, CQT, ruido de colores y liberación de memoria.

3. NUEVO RUMBO: TRANSCRIPCIÓN MUSICAL DE BAJO Y GUITARRA

En conversaciones posteriores, el proyecto cambió de rumbo nuevamente. Se migró de detección de eventos sonoros (SED) a transcripción musical de notas y posición en el diapasón, aplicado a:

Bajo (monofónico): dataset IDMT-SMT-BASS-SINGLE-TRACKS.

Guitarra (monofónico y polifónico): dataset IDMT-SMT-GUITAR.

Motivación: Hay particular interés en encontrar la posición real de cada nota (cuerda y traste), porque una misma nota (mismo pitch MIDI) se puede tocar en diferentes lugares del diapasón. Esto es relevante para aplicaciones de educación musical y transcripción automática.

Nuevos datasets:

IDMT-SMT-BASS-SINGLE-TRACKS:

17 líneas de bajo de diferentes estilos.

Anotaciones por nota: onset, offset, pitch (MIDI), string number (1-4), fret number (0-24), plucking style (FS, PK, MU, SP, ST), expression style (NO, HA, DN, BE, VI, SL).

Grabado con bajo Fame Baphomet 4 NTB, 44.1 kHz, 16 bits.

Formato de anotación: XML con estructura <instrumentRecording><globalParameter><audioFileName>...</audioFileName></globalParameter><transcription><event><pitch>...</pitch><onsetSec>...</onsetSec><offsetSec>...</offsetSec><fretNumber>...</fretNumber><stringNumber>...</stringNumber><excitationStyle>...</excitationStyle><expressionStyle>...</expressionStyle></event></transcription></instrumentRecording>.

IDMT-SMT-GUITAR:

Cuatro subconjuntos (dataset1 a dataset4).

Dataset 1: notas individuales y acordes.

Dataset 2: 12 licks monofónicos y polifónicos.

Dataset 3: 5 piezas musicales cortas (monofónicas o con algo de polifonía).

Dataset 4: 64 piezas cortas en 8 géneros, con anotaciones de acordes, onsets, patrones rítmicos y textura.

Grabado con varias guitarras (Fender Stratocaster, Gibson Les Paul, Ibanez RG2820, etc.), 44.1 kHz, 16 o 24 bits.

Formato de anotación: XML (datasets 1-3) y CSV/TXT/SVL (dataset 4).

Nuevos estilos de ejecución:

Bajo: 5 plucking styles (FS, PK, MU, SP, ST) y 6 expression styles (NO, HA, DN, BE, VI, SL).

Guitarra: 3 plucking styles (FS, PK, MU) y 9 expression styles (BE, DN, FL, HA, NO, SL, ST, TR, VI).

Nueva arquitectura propuesta:

Se mantiene la idea de una CNN 1D para analizar la serie de tiempo, y la CQT (12 bins/octava, A4=440 Hz, 20 Hz–Nyquist) para visualización.

La salida del modelo deberá predecir, por cada frame: pitch (MIDI), string number, fret number, plucking style y expression style.

Para guitarra polifónica, la salida deberá ser multi-etiqueta (múltiples notas activas simultáneamente).

Herramientas actualizadas:

config.py con rutas para ambos datasets (BASS_DATASET_ROOT, GUITAR_DATASET_ROOT), sample rate 44100 (calidad CD), parámetros de CQT (BINS_PER_OCTAVE=12, FMIN_HZ=20, A4_HZ=440), y parámetros del modelo (pitch 0-127, cuerdas 4/6, trastes 0-24, estilos de bajo/guitarra).

Notebook de exploración 00_exploracion_bajo_CQT_ruido.ipynb con:

Parser específico para XML de IDMT-SMT-BASS (parse_idmt_xml).

Visualización Plotly interactiva (forma de onda + CQT + anotaciones superpuestas).

Selección aleatoria de audios con etiquetas raras.

Comparación con ruido blanco, rosa y azul.

Liberación explícita de memoria.

Problema resuelto: El error de Nyquist en la CQT se debía a que n_bins se calculaba con +1, lo que hacía que el último bin de la wavelet excediera Nyquist. La solución fue eliminar el +1 y usar sr=44100 (calidad CD), lo que permite calcular la CQT sin errores.

4. ESTADO ACTUAL Y RUMBO

Estado actual:

El proyecto tiene dos líneas: SED (DataSED) y transcripción musical (bajo + guitarra).

La línea de SED está en pausa, con un pipeline funcional y resultados documentados.

La línea de transcripción musical está en fase de exploración de datos, con un notebook que permite inspeccionar audios, anotaciones y CQT de forma interactiva.

El parser de anotaciones funciona para el XML de IDMT-SMT-BASS. Falta adaptarlo para el XML de IDMT-SMT-GUITAR (que tiene estructura similar pero con más campos).

El config.py está unificado para ambos datasets, con sample rate 44100 y parámetros de CQT corregidos.

Rumbo:

Completar la exploración de datos: Ejecutar el notebook con el dataset de bajo, validar el parser, y luego adaptarlo para guitarra (especialmente para el dataset 4, que usa CSV/TXT en lugar de XML).

Diseñar el formato canónico de eventos: Unificar la representación de notas para bajo y guitarra, incluyendo pitch, string, fret, plucking style y expression style.

Implementar el split train/val/test: Como script independiente (no en notebook), respetando la separación por pista para evitar data leakage.

Diseñar la arquitectura AuralNet para transcripción: CNN 1D o CRNN que procese la CQT y prediga, por frame, pitch + string + fret + estilos. Para guitarra polifónica, salida multi-etiqueta.

Entrenar y evaluar: Con métricas de transcripción musical (onset F1, pitch accuracy, string/fret accuracy, style accuracy).

Mantener la línea de SED en pausa: Documentada y funcional, por si se retoma en el futuro.

Decisión clave: El proyecto se enfoca ahora en transcripción musical de bajo y guitarra, con énfasis en la posición real de cada nota (cuerda y traste), usando una CNN 1D sobre la señal de audio y CQT para visualización. La línea de SED queda como legado documentado.

5. ARCHIVOS Y HERRAMIENTAS CLAVE

config.py: configuración unificada (rutas, audio, CQT, modelo, entrenamiento).

src/dataset.py: clase SoundEventDataset (SED, en pausa).

src/train.py: bucle de entrenamiento (SED, en pausa).

src/check_dataset.py, src/check_model.py, src/analizar_distribucion.py: validación (SED).

notebooks/bass/00_exploracion_bajo_CQT_ruido.ipynb: exploración de bajo (activo).

notebooks/guitar/ (pendiente): exploración de guitarra.

scripts/ (pendiente): splits, entrenamiento, evaluación masiva.

6. NOTAS FINALES

El proyecto ha evolucionado de SED a transcripción musical, pero mantiene la filosofía de usar CNN 1D sobre audio y CQT para visualización.

La calidad de audio se fijó en 44100 Hz (calidad CD) para ambos datasets.

El parser de anotaciones es específico para cada dataset; no se generaliza hasta validar la estructura real.

Los procesos pesados (splits, entrenamiento) vivirán en scripts independientes, no en notebooks.

La línea de SED queda documentada y funcional, pero en pausa.