# Proyecto 4 Deep

Comparación de un Transformer solo encoder (ENCO) y uno encoder-decoder (FLAN-T5-large).

- `Laboratorio4_1_completarSoloEncoder - Copy.ipynb`: modelo ENCO. No correr el bloque de entrenamiento; el modelo se carga desde `mini_bert_subtitulos.pth`. Al final hay una celda agregada `atencion_enco()` para el punto 2.
- `Laboratorio4_1_chatbotEncoderDecoder.ipynb`: FLAN-T5-large. Al final hay celdas agregadas para el conteo de parámetros (punto 1) y `atencion_t5()` (punto 2).
- `punto1_parametros.py`: conteo de parámetros y dimensiones de ambos modelos (punto 1).
  - `python punto1_parametros.py` (ENCO + FLAN-T5, descarga ~3 GB la primera vez)
  - `python punto1_parametros.py --solo-enco`
