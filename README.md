# AuralNet

**AuralNet** es un proyecto de investigación y desarrollo de modelos de
aprendizaje profundo para transcribir interpretaciones de bajo y
guitarra a partir de audio. El objetivo es detectar notas, su
información temporal, posición en el instrumento y técnicas de
ejecución/expresión, para facilitar la generación posterior de notación
musical y tablatura.

> **Estado del proyecto:** este documento registra las decisiones y el
> diseño acordados durante las conversaciones de noviembre--diciembre de
> 2026. No implica que todas las funcionalidades estén implementadas ni
> que los modelos hayan completado entrenamientos experimentales. Las
> implementaciones y resultados deben verificarse antes de considerarlos
> terminados.

------------------------------------------------------------------------

## 1. Objetivos

AuralNet contempla dos modelos principales:

-   **AuralNet Bass:** especializado en bajo eléctrico monofónico.
-   **AuralNet Guitar:** especializado en guitarra, con capacidad
    polifónica.

Ambos modelos buscan estimar:

-   Pitch de cada nota (MIDI).
-   Onset y offset.
-   Duración.
-   Cuerda y traste.
-   Técnica de ejecución (*pluck*).
-   Técnica de expresión (*expression*).

La salida debe conservar suficiente información para reconstruir la
interpretación en partitura y tablatura.

### 1.1 Diferencias entre instrumentos

  -----------------------------------------------------------------------
  Característica          Bajo                    Guitarra
  ----------------------- ----------------------- -----------------------
  Supuesto principal      Monofonía               Polifonía

  Notas simultáneas       No permitidas en el     Permitidas
                          decodificador           

  Pitch                   Sí                      Sí

  Onset / offset          Sí                      Sí

  Cuerda / traste         Sí                      Sí

  Técnicas                Sí, según               Sí, según
                          disponibilidad de       disponibilidad de
                          etiquetas               etiquetas
  -----------------------------------------------------------------------

La monofonía del bajo es una restricción del instrumento/modelo, no una
razón para descartar ejemplos incorrectamente anotados. La guitarra debe
admitir eventos simultáneos y atributos independientes por nota.

------------------------------------------------------------------------

## 2. Datasets identificados

Los datasets originales se mantienen fuera del repositorio, en la unidad
de datos:

``` text
/mnt/f/DATASETS/
```

No se deben modificar los archivos originales. Cada conjunto requiere un
adaptador de lectura propio porque sus estructuras, formatos y cobertura
de etiquetas son diferentes.

### 2.1 GuitarSet

-   Página oficial del proyecto: https://guitarset.weebly.com/
-   Descarga en Zenodo: https://zenodo.org/records/3371780
-   Repositorio y herramientas: https://github.com/marl/GuitarSet

Contiene fragmentos de guitarra acústica con anotaciones temporales y
musicales. Incluye información de pitch, contornos, cuerda, traste,
acordes, beats y otros metadatos. La estructura observada localmente es:

``` text
GuitarSet/
├── audio/
└── annotation_jams/
    ├── comp_jams/
    └── solo_jams/
```

Las anotaciones `.jams` de `comp_jams` y `solo_jams` deben emparejarse
con sus audios correspondientes. El adaptador debe preservar el tipo de
interpretación (`comp` o `solo`) y los metadatos originales.

### 2.2 IDMT-SMT-GUITAR

-   Página de Fraunhofer IDMT:
    https://www.idmt.fraunhofer.de/en/publications/datasets/guitar.html
-   Descarga en Zenodo: https://zenodo.org/records/7544110

Incluye cuatro subconjuntos con características distintas. El primer
subconjunto contiene licks monofónicos y polifónicos y técnicas de
ejecución/expresión; otros subconjuntos contienen eventos individuales,
piezas cortas y material para reconocimiento de acordes y ritmo.

Estructura local observada:

``` text
IDMT-SMT-GUITAR/
├── dataset1/
│   ├── Fender Strat Clean Neck SC/
│   │   ├── annotation/
│   │   └── audio/
│   ├── Fender Strat Clean Neck SC Chords/
│   │   ├── annotation/
│   │   └── audio/
│   └── ...
├── dataset2/
│   ├── annotation/
│   └── audio/
├── dataset3/
│   ├── annotation/
│   └── audio/
└── dataset4/
```

**Regla de implementación:** en `dataset1`, cada subcarpeta debe
inspeccionarse por separado. No se debe asumir que existe una carpeta
global de anotaciones. Los formatos de anotación y las reglas de
emparejamiento deben validarse por subconjunto.

### 2.3 IDMT-SMT-BASS-SINGLE-TRACKS

-   Página de Fraunhofer IDMT:
    https://www.idmt.fraunhofer.de/en/publications/datasets/bass_lines.html
-   Descarga en Zenodo: https://zenodo.org/records/7544099

Contiene 17 líneas de bajo con anotaciones de onset, offset, pitch,
cuerda, traste y categorías de técnicas de ejecución y expresión. Es
especialmente relevante para evaluar transcripción y posición en el
diapasón. No contiene todas las técnicas que quisiéramos modelar, por
ejemplo hammer-on y pull-off.

### 2.4 IDMT-SMT-BASS

-   Página de Fraunhofer IDMT:
    https://www.idmt.fraunhofer.de/en/publications/datasets/bass.html
-   Descarga en Zenodo: https://zenodo.org/records/7188892

Contiene aproximadamente 3.6 horas y 4300 archivos WAV de notas
individuales. Es útil para ampliar ejemplos de notas y técnicas, pero no
equivale a un conjunto de líneas polifónicas ni necesariamente
proporciona anotaciones de cuerda/traste y eventos musicales con la
misma granularidad que `IDMT-SMT-BASS-SINGLE-TRACKS`.

### 2.5 G&N (Gill & Nolan)

Referencia del trabajo que describe el conjunto:
https://doi.org/10.5334/tismir.23

Se ha identificado como un conjunto de 42 pistas monofónicas de guitarra
eléctrica con anotaciones de eventos y técnicas, incluyendo
bend/release, slide, hammer-on, pull-off y vibrato. La disponibilidad y
los derechos de acceso al audio original deben comprobarse antes de
integrarlo: no se debe asumir que el artículo proporciona una descarga
pública directa.

### 2.6 DadaGP

-   Repositorio: https://github.com/dada-bots/dadaGP
-   Artículo: https://archives.ismir.net/ismir2021/paper/000076.pdf

Contiene canciones GuitarPro convertidas a secuencias de tokens. Puede
servir como recurso complementario para estudiar estructura musical y
tablaturas, pero **no sustituye datasets con audio y anotaciones
temporales alineadas**.

### 2.7 Reglas para incorporar nuevos datasets

Antes de integrar un conjunto nuevo se debe verificar:

1.  Licencia y condiciones de uso.
2.  Existencia y formato del audio.
3.  Existencia de anotaciones alineadas con el audio.
4.  Unidad temporal y frecuencia de muestreo.
5.  Definición de pitch, cuerda y traste.
6.  Cobertura de técnicas.
7.  Identificadores de sesión/grabación.
8.  Posibilidad de separar train, validation y test sin fuga de
    información.

No todos los datasets son intercambiables. Los campos no disponibles
deben permanecer ausentes; no se deben inventar etiquetas.

------------------------------------------------------------------------

## 3. Pipeline de consolidación de anotaciones

El primer bloque ejecutable del notebook debe escanear los datasets,
emparejar audios y anotaciones y generar una representación canónica.

### 3.1 Directorios de salida propuestos

``` text
/mnt/f/DATASETS/AuralNet_Consolidated/
├── annotations_master.csv
├── audio_manifest.csv
├── pairing_report.csv
└── preprocessing_report.json
```

-   `annotations_master.csv`: una fila por evento anotado.
-   `audio_manifest.csv`: inventario de audios y sus metadatos/rutas.
-   `pairing_report.csv`: resultado del emparejamiento, incluidos
    faltantes y errores.
-   `preprocessing_report.json`: resumen de ejecución, conteos,
    versiones y advertencias.

### 3.2 Esquema canónico inicial

  Campo               Significado
  ------------------- ---------------------------------------
  `dataset`           Dataset de procedencia
  `dataset_subset`    Subconjunto o partición
  `instrument`        `bass` o `guitar`
  `recording_id`      Identificador estable de grabación
  `audio_path`        Ruta absoluta al audio
  `annotation_path`   Ruta absoluta a la anotación original
  `event_id`          Identificador del evento
  `onset`             Inicio en segundos
  `offset`            Final en segundos
  `duration`          Duración en segundos
  `pitch_midi`        Pitch MIDI, si existe
  `string`            Cuerda, si existe
  `fret`              Traste, si existe
  `pluck`             Técnica de ejecución, si existe
  `expression`        Técnica de expresión, si existe
  `annotation_type`   Tipo/formato de anotación
  `session_id`        Sesión, si existe
  `split_group`       Grupo indivisible para crear splits

El esquema puede ampliarse para preservar campos específicos de cada
dataset. Se recomienda incluir además una columna de metadatos
originales serializados o una referencia inequívoca al evento fuente,
sin perder la trazabilidad.

### 3.3 Emparejamiento y auditoría

El pipeline debe:

1.  Descubrir los archivos de audio.
2.  Descubrir los archivos de anotaciones.
3.  Aplicar reglas específicas del dataset y subconjunto.
4.  Verificar la existencia de cada archivo emparejado.
5.  Detectar audios sin anotación.
6.  Detectar anotaciones sin audio.
7.  Detectar duplicados y colisiones de identificadores.
8.  Capturar errores de lectura y formatos no reconocidos.
9.  Comprobar rangos temporales y valores inválidos.
10. Emitir un informe reproducible.

El emparejamiento no debe depender exclusivamente de coincidencias
parciales de nombres. Cuando existan identificadores oficiales o
relaciones explícitas en los metadatos, deben tener prioridad.

### 3.4 Principio de normalización

La normalización no debe destruir información. Se conservarán:

-   Rutas y nombres originales.
-   Dataset y subconjunto de origen.
-   Identificadores originales.
-   Etiquetas originales.
-   Metadatos necesarios para reconstruir la interpretación.

Los valores que no existan en un dataset se mantendrán como nulos
(`NaN`/vacíos). No se asignará una técnica por defecto si no está
anotada.

------------------------------------------------------------------------

## 4. Preparación de audio y generación de splits

Una vez generado y auditado el CSV maestro, el resto del pipeline debe
tomarlo como fuente central. Los procesos posteriores no deben volver a
emparejar los archivos de forma independiente.

### 4.1 Flujo de datos

``` text
Datasets originales
       |
       v
Escaneo y adaptadores por dataset
       |
       v
Emparejamiento audio-anotación
       |
       v
annotations_master.csv
       |
       v
Parsing y preparación de audio
       |
       v
Manifiestos train / validation / test
       |
       v
Feature extraction y entrenamiento
```

Las rutas absolutas del audio y las referencias a las anotaciones deben
permanecer disponibles en los manifiestos.

### 4.2 División

Se acordó la siguiente proporción:

  ------------------------------------------------------------------------
  Conjunto                                Proporción Uso
  --------------------- ---------------------------- ---------------------
  Train                                          70% Actualización de
                                                     pesos

  Validation                                     15% Selección de
                                                     checkpoint, early
                                                     stopping y ajuste de
                                                     hiperparámetros

  Test                                           15% Evaluación final
  ------------------------------------------------------------------------

La separación debe hacerse por sesión o grabación completa para evitar
que ventanas de una misma interpretación aparezcan en conjuntos
distintos. Si un dataset no proporciona `session_id`, se utilizará un
identificador de grabación como grupo indivisible y se documentará el
fallback.

Todos los modelos y arquitecturas comparados deben utilizar exactamente
los mismos manifiestos. Se debe guardar la semilla, la versión del CSV
maestro y el identificador de los splits.

**Importante:** la proporción 70/15/15 puede no ser exactamente
alcanzable por número de eventos si los grupos de grabación tienen
tamaños diferentes. Se debe priorizar no dividir grabaciones y reportar
las proporciones efectivas.

### 4.3 Uso correcto de los conjuntos

-   **Train:** calcula la pérdida y actualiza los parámetros.
-   **Validation:** compara modelos, selecciona el mejor checkpoint y
    permite ajustar hiperparámetros.
-   **Test:** se reserva para la evaluación final. No debe usarse para
    seleccionar arquitecturas, umbrales ni checkpoints.

------------------------------------------------------------------------

## 5. Arquitecturas propuestas

Se compararán cuatro familias:

  -----------------------------------------------------------------------
  Familia                 Representación          Idea principal
  ----------------------- ----------------------- -----------------------
  CNN 1D                  Características         Modelado de patrones
                          organizadas             temporales
                          temporalmente           

  CNN 2D                  Representación          Extracción de patrones
                          tiempo-frecuencia       locales espectrales y
                                                  temporales

  Híbrida 2D→1D           Bloque espectral 2D     Combinar estructura
                          seguido de temporal 1D  espectral y dinámica
                                                  temporal

  RAW 1D                  Forma de onda           Aprender directamente
                                                  desde la señal de audio
  -----------------------------------------------------------------------

Cada familia tendrá tres capacidades:

-   `tiny`
-   `base`
-   `wide`

Se construirán variantes para bajo y guitarra, con restricciones de
decodificación específicas por instrumento.

### 5.1 Representación de eventos

Las salidas conceptuales previstas son:

``` text
heat   -> detección de notas
dur    -> duración
off    -> offset
pluck  -> técnica de ejecución
expr   -> técnica de expresión
```

Dimensiones de referencia:

``` text
heat  [B, C, T]
dur   [B, C, T]
off   [B, C, T]
pluck [B, C, P, T]
expr  [B, C, E, T]
```

Donde:

-   `B`: tamaño del batch.
-   `C`: clases/posiciones de cuerda y traste.
-   `P`: clases de técnica de ejecución.
-   `E`: clases de expresión.
-   `T`: pasos temporales de salida.

Las técnicas deben asociarse a cada evento/clase, no ser una etiqueta
global por frame. Esto evita que las técnicas de notas simultáneas se
sobrescriban entre sí.

La posición debe representar cuerda × traste cuando el objetivo sea
reconstruir digitación. El pitch MIDI por sí solo no determina una
posición única en el diapasón.

------------------------------------------------------------------------

## 6. Visualización y análisis de arquitecturas

El notebook debe mostrar, para cada modelo:

-   Diagrama o resumen de capas.
-   Tipo y nombre de cada capa.
-   Forma de entrada y salida por capa.
-   Parámetros entrenables y no entrenables por capa.
-   Total de parámetros.
-   MACs aproximados.
-   Campo receptivo temporal cuando sea calculable.
-   Representación de entrada, backbone, cabezas y salidas.

Las dimensiones deben comprobarse con un `forward` real y, cuando sea
posible, hooks de PyTorch. Los MACs deben documentarse como estimaciones
y no confundirse con FLOPs: según la convención, una
multiplicación-acumulación puede contabilizarse como uno o dos FLOPs.

------------------------------------------------------------------------

## 7. Evaluación

La evaluación debe medir tanto la detección de eventos como la calidad
musical de la transcripción.

### 7.1 Métricas generales

-   Precision.
-   Recall.
-   F1.
-   AP y mAP.
-   mAP@50.
-   mAP@50:95.
-   Error de onset.
-   Error de offset.
-   Error de duración.
-   Exactitud de pitch.
-   Exactitud de cuerda y traste.
-   F1 por técnica de ejecución y expresión.
-   Parámetros, MACs, latencia y memoria.

### 7.2 IoU temporal

Para eventos musicales, la intersección sobre unión puede aplicarse a
intervalos temporales:

\[ IoU =
`\frac{\text{duración de la intersección}}{\text{duración de la unión}}`{=tex}
\]

La predicción y la anotación real deben corresponder a la misma
clase/identidad musical según la regla de emparejamiento definida.

### 7.3 AP y mAP

AP (*Average Precision*) resume la curva Precision-Recall de una clase
al variar el umbral de confianza.

mAP (*mean Average Precision*) promedia AP entre las clases evaluadas:

\[ mAP = `\frac{1}{C}`{=tex}`\sum`{=tex}\_{c=1}\^{C} AP_c \]

-   **mAP@50:** evalúa con un umbral de IoU de 0.50.
-   **mAP@50:95:** promedia los resultados con umbrales IoU de 0.50 a
    0.95 en pasos de 0.05.

mAP@50:95 es más exigente con la localización temporal. Sin embargo, mAP
no sustituye las métricas musicales: una detección temporal correcta
puede tener una cuerda o traste incorrectos.

### 7.4 Emparejamiento de eventos

El evaluador debe definir y documentar:

1.  Qué identidad debe coincidir (por ejemplo, pitch o posición
    cuerda-traste).
2.  Qué criterio temporal se aplica (IoU y/o tolerancia de onset).
3.  Cómo se resuelven varias predicciones para una misma nota.
4.  Cómo se manejan eventos simultáneos.
5.  Cómo se tratan etiquetas ausentes o no aplicables.

Se recomienda emparejamiento uno a uno para impedir que varias
predicciones reciban crédito por una sola anotación real.

### 7.5 Métricas específicas

  Métrica                    Bajo              Guitarra
  -------------------------- ----------------- -----------------
  mAP@50 y mAP@50:95         Sí                Sí
  Precision / Recall / F1    Sí                Sí
  Error de onset y offset    Sí                Sí
  Pitch                      Sí                Sí
  Cuerda y traste            Sí                Sí
  Pluck / expression         Según etiquetas   Según etiquetas
  Violaciones de monofonía   Sí                No aplica
  Notas simultáneas          No aplica         Sí

Las métricas deben calcularse únicamente sobre las etiquetas disponibles
y con cobertura explícita. No se debe interpretar una etiqueta ausente
como una clase negativa.

------------------------------------------------------------------------

## 8. Entrenamiento, checkpoints y recuperación

Cada experimento debe tener una carpeta independiente para evitar
sobrescribir resultados de otras arquitecturas o instrumentos.

Estructura propuesta:

``` text
runs/
├── bass/
│   └── auralnet_bass_1d/
│       └── experiment_001/
│           ├── weights/
│           │   ├── best.pt
│           │   └── last.pt
│           ├── results.csv
│           ├── results.png
│           ├── args.yaml
│           └── metrics.json
└── guitar/
    └── auralnet_guitar_2d/
        └── experiment_001/
            ├── weights/
            │   ├── best.pt
            │   └── last.pt
            ├── results.csv
            ├── results.png
            ├── args.yaml
            └── metrics.json
```

### 8.1 Archivos de pesos

-   `best.pt`: pesos del checkpoint con mejor resultado de validación.
-   `last.pt`: último checkpoint guardado.

### 8.2 Checkpoint completo

Para reanudar correctamente, el checkpoint debe conservar, como mínimo:

-   Estado del modelo.
-   Estado del optimizador.
-   Estado del scheduler.
-   Estado del GradScaler, si se usa precisión mixta.
-   Época y paso actual.
-   Mejor métrica de validación.
-   Estados aleatorios de Python, NumPy y PyTorch.
-   Configuración del experimento y referencias a los datos/splits.

Guardar `last.pt` periódicamente y al final de cada época. Actualizar
`best.pt` cuando mejore la métrica de validación elegida.

### 8.3 Progreso en terminal

Se busca una presentación similar a la de YOLO, con:

-   Época actual y total.
-   Progreso de batches.
-   Componentes de pérdida.
-   Learning rate.
-   Tiempo por batch y por época.
-   Uso de memoria GPU cuando esté disponible.
-   Métricas de validación.
-   Indicador de mejor checkpoint.

### 8.4 Comandos previstos

Iniciar entrenamiento:

``` bash
python scripts/train.py \
    --instrument bass \
    --model auralnet_bass_1d
```

Reanudar automáticamente:

``` bash
python scripts/train.py \
    --instrument bass \
    --model auralnet_bass_1d \
    --resume auto
```

Cargar un checkpoint para inferencia:

``` bash
python scripts/predict.py \
    --instrument bass \
    --weights runs/bass/auralnet_bass_1d/experiment_001/weights/best.pt
```

Estos comandos describen la interfaz prevista; deben ajustarse a los
argumentos que finalmente implemente cada script.

------------------------------------------------------------------------

## 9. Organización propuesta del repositorio

Los datasets originales permanecen fuera del repositorio. Una
organización de trabajo propuesta es:

``` text
AuralNet/
├── configs/
│   ├── bass/
│   └── guitar/
├── data/
│   ├── processed/
│   └── splits/
├── scripts/
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── common.py
├── models/
├── runs/
│   ├── bass/
│   └── guitar/
├── notebooks/
├── config.py
└── requirements.txt
```

-   `configs/`: configuraciones por instrumento, arquitectura y
    capacidad.
-   `data/processed/`: datos derivados, cachés y manifiestos si
    corresponde.
-   `data/splits/`: manifiestos compartidos de train, validation y test.
-   `scripts/`: procesos ejecutables independientes.
-   `models/`: definiciones de arquitecturas.
-   `runs/`: checkpoints, métricas y resultados.
-   `notebooks/`: exploración, visualización y experimentación ligera.

No se deben almacenar los datasets originales en `data/raw/` dentro del
repositorio. Se mantienen en `/mnt/f/DATASETS/`.

------------------------------------------------------------------------

## 10. Notebooks y visualización

El notebook de arquitectura debe documentar cada sección con celdas
Markdown y explicar:

-   Qué hace cada bloque.
-   Qué archivos produce.
-   Cómo se usan esos archivos.
-   Cómo se selecciona una arquitectura.
-   Cómo se ejecuta, reanuda y evalúa un entrenamiento.

Se solicitó que **todas las gráficas utilicen un tema oscuro** de forma
consistente: fondo oscuro, texto claro, cuadrículas discretas y leyendas
legibles. La configuración debe centralizarse para evitar estilos
distintos entre secciones.

------------------------------------------------------------------------

## 11. Estado del proyecto

La siguiente tabla distingue decisiones de diseño de trabajo
efectivamente validado:

  -------------------------------------------------------------------------
  Área                                  Estado registrado
  ------------------------------------- -----------------------------------
  Objetivos y alcance                   Definidos

  Datasets candidatos                   Identificados y parcialmente
                                        inspeccionados

  Estructuras locales de GuitarSet e    Inspeccionadas mediante listados
  IDMT-SMT-GUITAR                       proporcionados

  Familias de arquitecturas             Especificadas

  Salidas event-wise                    Especificadas

  Splits 70/15/15                       Política definida

  Métricas de evaluación                Definidas conceptualmente

  Checkpoints y reanudación             Diseño definido

  Notebook final integrado              Pendiente de
                                        implementación/verificación

  Pipeline CSV maestro                  Pendiente de
                                        implementación/verificación

  Adaptadores para todos los formatos   Pendientes de
                                        implementación/verificación

  Scripts completos de                  Pendientes de verificación integral
  entrenamiento/evaluación/predicción   

  Entrenamiento comparativo real        No validado todavía
  -------------------------------------------------------------------------

No debe afirmarse que un entrenamiento terminó correctamente ni que una
arquitectura supera a otra hasta contar con ejecuciones reproducibles y
resultados registrados.

------------------------------------------------------------------------

## 12. Próximos pasos

Orden recomendado:

1.  Implementar el escaneo y emparejamiento de audio/anotaciones por
    dataset.
2.  Validar los adaptadores con muestras reales de cada formato.
3.  Generar `annotations_master.csv` y revisar el informe de
    emparejamiento.
4.  Comprobar que los eventos normalizados conservan los metadatos
    originales.
5.  Generar splits 70/15/15 por grabación/sesión y verificar que no
    existe intersección entre conjuntos.
6.  Conectar los manifiestos con el parser de audio y el
    `WindowDataset`.
7.  Corregir y probar las cabezas event-wise, pérdidas y
    decodificadores.
8.  Validar cada arquitectura con pruebas de forward, gradientes y
    overfit en un subconjunto pequeño.
9.  Ejecutar entrenamientos iniciales para bajo y guitarra.
10. Comparar arquitecturas usando los mismos splits y protocolo de
    evaluación.
11. Realizar la evaluación final sobre test una sola vez, después de
    seleccionar los modelos.

------------------------------------------------------------------------

## 13. Referencias y enlaces de datasets

  -------------------------------------------------------------------------------------------------------------
  Dataset                             Descarga / referencia
  ----------------------------------- -------------------------------------------------------------------------
  GuitarSet                           https://zenodo.org/records/3371780

  GuitarSet --- proyecto              https://github.com/marl/GuitarSet

  IDMT-SMT-GUITAR                     https://zenodo.org/records/7544110

  IDMT-SMT-GUITAR --- Fraunhofer      https://www.idmt.fraunhofer.de/en/publications/datasets/guitar.html

  IDMT-SMT-BASS-SINGLE-TRACKS         https://zenodo.org/records/7544099

  IDMT-SMT-BASS-SINGLE-TRACKS ---     https://www.idmt.fraunhofer.de/en/publications/datasets/bass_lines.html
  Fraunhofer                          

  IDMT-SMT-BASS                       https://zenodo.org/records/7188892

  IDMT-SMT-BASS --- Fraunhofer        https://www.idmt.fraunhofer.de/en/publications/datasets/bass.html

  G&N --- referencia académica        https://doi.org/10.5334/tismir.23

  DadaGP                              https://github.com/dada-bots/dadaGP

  DadaGP --- artículo                 https://archives.ismir.net/ismir2021/paper/000076.pdf
  -------------------------------------------------------------------------------------------------------------

### Consideraciones de licencia

Consultar la licencia y las condiciones de redistribución de cada
dataset antes de compartir audio, anotaciones originales o versiones
derivadas. Por ejemplo, las páginas de Fraunhofer IDMT indican
condiciones de uso específicas para sus datasets. AuralNet debe
conservar las atribuciones y referencias correspondientes.

------------------------------------------------------------------------

## 14. Principios de reproducibilidad

Cada experimento debe registrar:

-   Identificador y fecha del experimento.
-   Instrumento, arquitectura y capacidad.
-   Configuración completa e hiperparámetros.
-   Versión o hash del CSV maestro.
-   Identificador y semilla de los splits.
-   Datasets y subconjuntos incluidos.
-   Versiones de dependencias y entorno.
-   Métrica usada para seleccionar `best.pt`.
-   Checkpoints y métricas por época.
-   Resultado final sobre test.

**Principio central:** dos arquitecturas solo se deben comparar si
utilizan los mismos datos, las mismas divisiones, el mismo protocolo de
evaluación y criterios equivalentes de selección de checkpoint.
