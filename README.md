# Atenea TFM Coach

Aplicacion web para estudiar un `TFM` y contenidos de clase a partir de documentos como `PDF`, `TXT` y `MD`. La app organiza el material en un mapa de estudio, responde preguntas con citas y propone un examen socratico adaptativo.

## Autor

- Autor: Alvaro Martinez Quilis
- Modelo utilizado: Codex basado en GPT-5

## Estructura de ramas

- `main`: solo documentacion y especificaciones en `docs/`
- `codex/v1.0`: primera implementacion funcional con codigo, Docker y pruebas

## Flujo de entrega

1. En `main` se define el producto, la arquitectura y los criterios de evaluacion.
2. En `v1.0` se implementa la aplicacion iterando a partir de esas especificaciones.

## Caracteristicas de v1.0

- Biblioteca con subida de `PDF`, `TXT` y `MD`
- Indexacion en `PGVector`
- Mapa de estudio jerarquico generado desde el corpus
- Preguntas con citas recuperadas del vector store
- Examen socratico adaptativo con historial

## Build y run

La rama `main` no contiene implementacion. La app funcional vive en `codex/v1.0`.

### Opcion recomendada con Docker

1. Copiar `.env.example` a `.env`
2. Configurar una de estas opciones:
   - `OPENAI_API_KEY` para la ruta propietaria recomendada
   - `OLLAMA_BASE_URL` y modelos Ollama para la ruta local
3. Lanzar `docker compose up --build`
4. Abrir `http://localhost:8000`

### Opcion local sin Docker

1. Si ya existe `.venv` y fue creada con otra version de Python, recrearla
2. Crear un entorno virtual con `python3.12 -m venv .venv`
3. Activarlo con `source .venv/bin/activate`
4. Verificar que `python --version` devuelve `3.12.x`
5. Instalar dependencias con `python -m pip install --upgrade pip` y `python -m pip install -r requirements.txt`
6. Configurar `.env`
7. Levantar PostgreSQL con `docker compose up -d db`
8. Asegurarse de que `ollama serve` este corriendo si se usa el backend local
9. Ejecutar `uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload`

## Variables de entorno importantes

- `DATABASE_URL`: conexion a PostgreSQL
- `OPENAI_API_KEY`: activa el proveedor propietario por defecto
- `OLLAMA_BASE_URL`: activa el proveedor local cuando no se usa OpenAI
- `EMBED_DIM`: dimension del embedding usado por el vector store

## Notas de demo

- Si se usa OpenAI, la configuracion por defecto esta pensada para una demo rapida.
- Si se usa Ollama, la configuracion de ejemplo usa `qwen2.5:0.5b` para generacion y `qwen3-embedding:0.6b` para embeddings con `EMBED_DIM=1024`.
- Los transcripts de clase de este workspace no se versionan; se suben manualmente desde la interfaz.

## Objetivo academico

El proyecto esta planteado para demostrar:

- Spec Driven Development
- RAG con base de datos vectorial
- trabajo con documentos academicos y transcripts
- iteracion por commits y ramas separadas
