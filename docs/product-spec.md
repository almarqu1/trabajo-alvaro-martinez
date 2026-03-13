# Product Spec

## Vision

Atenea TFM Coach ayuda a convertir notas dispersas, transcripts de clase y papers en una experiencia de estudio guiada. La aplicacion primero estructura el conocimiento y despues entrena al usuario con preguntas socraticas adaptativas.

## Problema

Quien prepara un `TFM` o una asignatura avanzada suele tener:

- apuntes en varios formatos
- ideas repetidas o mal organizadas
- dificultad para detectar lagunas de conocimiento
- poca trazabilidad entre respuesta y fuente

## Usuario principal

Estudiante de master o TFM que necesita:

- centralizar materiales
- generar una estructura de estudio clara
- consultar contenidos con citas
- autoevaluarse de forma iterativa

## Capacidades del producto

### 1. Biblioteca

- subir documentos `PDF`, `TXT` y `MD`
- guardar titulo, tipo, origen y estado de ingesta
- mostrar un listado de documentos cargados

### 2. Mapa de estudio

- generar un temario jerarquico a partir del corpus
- resumir bloques tematicos
- incluir referencias a los documentos de origen

### 3. Preguntar

- formular preguntas libres sobre el corpus
- obtener respuesta sintetica
- mostrar citas trazables a fragmentos concretos

### 4. Examen socratico

- iniciar una sesion por tema o ambito general
- plantear una pregunta cada vez
- evaluar la respuesta del usuario
- detectar debilidades y adaptar la siguiente pregunta

## Pantallas minimas

- `Biblioteca`
- `Mapa de estudio`
- `Preguntar`
- `Modo examen`

## Requisitos funcionales

- La app debe permitir trabajar sin autenticacion.
- La app debe soportar un solo usuario en `v1.0`.
- La app debe poder ejecutarse localmente con Docker.
- La app debe mostrar citas en las respuestas de `Q&A`.
- La app debe persistir documentos y sesiones de examen.
- La app debe mostrar estados vacios claros cuando no haya documentos o sesiones.
- La app debe reflejar el estado de cada documento como `pending`, `indexed` o `failed`.

## Requisitos no funcionales

- interfaz simple y clara
- trazabilidad entre respuesta y fuente
- arquitectura preparada para cambiar de proveedor LLM
- codigo suficientemente modular para extender el proyecto

## Fuera de alcance en v1.0

- multiusuario
- integraciones con LMS, Drive o Mendeley
- planificador calendario
- flashcards automaticas
- flujo multiagente complejo
