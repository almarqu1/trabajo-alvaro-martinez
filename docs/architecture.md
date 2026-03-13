# Architecture

## Stack

- Backend: `Python + FastAPI`
- UI: `Jinja2 + HTML + CSS`
- Persistencia: `PostgreSQL`
- Vector store: `PGVector`
- Ingesta y retrieval: `LlamaIndex`
- Proveedor LLM: capa abstracta con soporte inicial para `OpenAI` y `Ollama`

## Componentes

### Aplicacion web

Responsable de:

- servir pantallas
- recibir uploads
- lanzar operaciones de estudio y examen

### Servicio de persistencia

Responsable de:

- documentos
- mapas de estudio generados
- sesiones de examen

### Servicio RAG

Responsable de:

- leer documentos
- extraer texto
- generar embeddings
- indexar chunks en PGVector
- recuperar citas relevantes

### Servicio de estudio

Responsable de:

- condensar el corpus
- generar outline jerarquico
- devolver referencias fuente

### Servicio de examen

Responsable de:

- crear sesiones
- generar pregunta inicial
- evaluar respuestas
- decidir siguiente accion

## Flujo de datos

1. El usuario sube un documento.
2. La aplicacion guarda el fichero en disco local.
3. El servicio de ingesta extrae el texto y guarda metadatos.
4. El servicio RAG indexa el contenido en PGVector.
5. El usuario genera mapa de estudio o formula una pregunta.
6. El sistema recupera contexto relevante y llama al proveedor LLM.
7. La respuesta se muestra junto a citas o se guarda en la sesion de examen.

## Interfaces de datos

### Documento

- `id`
- `title`
- `type`
- `source`
- `status`
- `content_text`
- `file_path`

### Chunk/cita

- `document_id`
- `text`
- `page_or_section`
- `score`

### Tema estructurado

- `title`
- `summary`
- `children`
- `source_refs`

### Sesion de examen

- `session_id`
- `topic`
- `question`
- `user_answer`
- `score`
- `weak_topics`
- `next_action`
- `history`

## Decisiones tecnicas

- UI server-side para reducir complejidad.
- Persistencia de metadatos propia y vectores en PGVector.
- Capa de proveedor LLM para permitir arquitectura hibrida.
- `v1.0` sin colas ni tareas background complejas.
- Extraccion de texto y indexacion en la misma peticion para simplificar la demo.
- Historial de examen persistido como JSON para evitar una modelizacion excesiva en `v1.0`.

## Evolucion futura

- multiusuario
- flashcards
- planificador de estudio
- ranking de debilidades
- orquestacion multiagente
