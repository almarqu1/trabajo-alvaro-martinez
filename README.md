# Atenea TFM Coach

Aplicacion web para estudiar un `TFM` y contenidos de clase a partir de documentos como `PDF`, `TXT` y `MD`. La app organiza el material en un mapa de estudio, responde preguntas con citas y propone un examen socratico adaptativo.

## Autor

- Autor: Alvaro Martinez Quilis
- Modelo utilizado: Codex basado en GPT-5

## Estructura de ramas

- `main`: solo documentacion y especificaciones en `docs/`
- `v1.0`: primera implementacion funcional con codigo, Docker y pruebas

## Flujo de entrega

1. En `main` se define el producto, la arquitectura y los criterios de evaluacion.
2. En `v1.0` se implementa la aplicacion iterando a partir de esas especificaciones.

## Build y run

La rama `main` no contiene implementacion.

Para ejecutar la aplicacion:

1. Cambiar a la rama `v1.0`
2. Configurar variables de entorno a partir de `.env.example`
3. Lanzar `docker compose up --build`
4. Abrir `http://localhost:8000`

## Objetivo academico

El proyecto esta planteado para demostrar:

- Spec Driven Development
- RAG con base de datos vectorial
- trabajo con documentos academicos y transcripts
- iteracion por commits y ramas separadas
