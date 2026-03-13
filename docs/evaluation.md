# Evaluation

## Objetivo de la demo

Demostrar que la app implementa el flujo completo:

- ingesta
- indexacion
- estructuracion del conocimiento
- preguntas con citas
- examen socratico adaptativo

## Escenarios de validacion

### Escenario 1. Ingesta

- subir un transcript de clase
- subir un paper o apunte del TFM
- comprobar que ambos aparecen en biblioteca

### Escenario 2. Mapa de estudio

- generar un mapa de estudio
- comprobar que aparecen temas, subtemas y resumenes
- comprobar que hay referencias a documentos

### Escenario 3. Preguntas con citas

- hacer una pregunta sobre el corpus
- comprobar que la respuesta incluye citas
- comprobar que las citas son trazables

### Escenario 4. Examen adaptativo

- iniciar una sesion
- responder mal a una pregunta
- comprobar que la siguiente insiste o simplifica
- responder bien despues
- comprobar que la siguiente profundiza o avanza

## Definicion de hecho para v1.0

- ejecuta localmente con Docker
- persiste documentos y sesiones
- usa PostgreSQL y PGVector
- soporta `PDF`, `TXT` y `MD`
- tiene README con build y run

## Riesgos de evaluacion

- ausencia de clave LLM valida
- diferencias entre proveedores
- documentos muy grandes o con OCR deficiente

## Medidas de mitigacion

- documentar variables de entorno
- soportar proveedor alternativo
- mantener una UI simple y un corpus pequeño para demo
