# Strategy

## Objetivo

Construir una primera version demostrable que enseñe con claridad el uso de `Spec Driven Development` y de un stack `RAG` aplicado a estudio academico.

## Principios

- documentacion antes que implementacion
- commits pequenos y trazables
- foco en una `v1.0` defendible
- dejar preparada la evolucion hacia casos mas avanzados del `TFM`

## Fase main

### Fase 1. Definicion del producto

- vision del producto
- alcance y limites
- historias de usuario
- arquitectura propuesta
- criterios de evaluacion

### Fase 2. Cierre de specs

- revision de pantallas
- cierre del flujo de datos
- definicion del plan de implementacion

## Fase v1.0

### Fase 3. Bootstrap tecnico

- FastAPI
- plantillas HTML server-side
- configuracion de entorno
- Docker y PostgreSQL con PGVector

### Fase 4. Persistencia e ingesta

- modelo de documentos
- almacenamiento de ficheros
- extraccion de texto
- indexacion en vector store

### Fase 5. Mapa de estudio

- agregacion de contenidos
- generacion de outline jerarquico
- referencias a documentos fuente

### Fase 6. Preguntas con citas

- retrieval semantico
- respuesta sintetica
- listado de citas trazables

### Fase 7. Examen socratico adaptativo

- inicio de sesion
- evaluacion de respuestas
- deteccion de temas debiles
- siguiente pregunta adaptada

### Fase 8. Validacion final

- pruebas basicas
- documentacion de ejecucion
- pulido de interfaz

## Riesgos asumidos

- Dependencia de claves API para la mejor experiencia.
- Diferencias de dimensiones entre modelos de embeddings.
- Coste de simplificar la UI para priorizar el flujo metodologico.

## Criterio de exito

La entrega es satisfactoria si cualquier evaluador puede ver claramente:

- que `main` contiene solo specs
- que `v1.0` implementa esas specs
- que la app sube documentos, responde con citas y examina adaptativamente
