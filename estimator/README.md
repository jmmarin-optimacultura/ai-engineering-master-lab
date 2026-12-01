# Estimator CAG - Servicio de Estimacion de Software con IA

Servicio de estimacion de proyectos de software impulsado por IA, utilizando una arquitectura **Cache Augmented Generation (CAG)**.

## Que es CAG y por que lo usamos

CAG (Cache Augmented Generation) es un patron de arquitectura donde el contexto relevante se inyecta directamente en el prompt del LLM como texto estatico. En esta fase del proyecto, las estimaciones de referencia se incluyen como ejemplos dentro del prompt del sistema, sin necesidad de una base de datos vectorial ni busqueda semantica.

Este enfoque es ideal para empezar porque:
- Es simple de implementar y depurar
- No requiere infraestructura adicional (ni embeddings, ni vector stores)
- Funciona bien cuando el volumen de contexto es manejable (pocos ejemplos)

En modulos posteriores del master, este servicio evolucionara a una arquitectura **RAG** (Retrieval Augmented Generation) con base de datos vectorial para manejar un volumen mayor de ejemplos.

## Requisitos previos

- **Docker** y **Docker Compose** instalados
- Una **API key** de OpenAI o Anthropic
- Python **NO** es necesario localmente — todo se ejecuta dentro del contenedor

## Inicio rapido con Docker (recomendado)

1. Clonar el repositorio y entrar al directorio:
   ```bash
   cd estimator
   ```

2. Copiar el archivo de variables de entorno y configurar las API keys:
   ```bash
   cp .env.example .env
   # Editar .env y poner tu API key real
   ```

3. Construir y levantar el servicio:
   ```bash
   docker compose up --build
   ```

4. El servicio estara disponible en `http://localhost:8000`

## Alternativa: ejecucion local sin Docker

```bash
uv sync
# Configurar .env con tus API keys
uv run uvicorn app.main:app --reload
```

## Probar el servicio

```bash
curl -X POST http://localhost:8000/api/v1/estimate \
  -H "Content-Type: application/json" \
  -d '{
    "transcription": "The client wants to build a mobile app for managing restaurant reservations. They need user registration, a restaurant search with filters by cuisine and location, a real-time reservation system with availability checking, push notifications for reservation confirmations and reminders, and an admin panel for restaurant owners to manage their listings and view analytics."
  }'
```

## Interfaz de chat (Streamlit)

`streamlit_app.py` es una interfaz de chat para pegar una transcripcion de reunion y ver la estimacion generandose en streaming, sin curl ni Swagger.

```bash
cd estimator          # obligatorio: ver la nota de abajo
uv sync
# Configurar .env con tus API keys (mismo fichero que usa la API)
uv run streamlit run streamlit_app.py
```

Se abre en [http://localhost:8501](http://localhost:8501).

- **Lanzalo desde `estimator/`.** La app importa el paquete `app` y lee `.env` con una ruta relativa; desde otro directorio falla al importar o al cargar la configuracion.
- **No necesita la API en marcha.** Llama al LLM directamente con el mismo system prompt que el endpoint `POST /api/v1/estimate`.
- **Proveedor y modelo:** se eligen con `LLM_PROVIDER` y `LLM_MODEL` en `.env`. Si los cambias, reinicia Streamlit (Ctrl+C y volver a lanzarlo): la configuracion se carga una sola vez por proceso y recargar la pagina no basta.
- **Configuracion invalida:** si falta la API key del proveedor elegido, la app muestra el error y no abre el chat.
- **Limites de la transcripcion:** minimo 50 caracteres (la misma regla que el endpoint) y maximo 100.000. Fuera de esos limites se muestra un aviso y no se llama al modelo.
- **Cada mensaje se estima por separado:** el historial se muestra en pantalla, pero al modelo solo se le envia la ultima transcripcion. Recargar la pagina borra el historial.
- **Barra lateral:** muestra el system prompt activo, los ejemplos CAG inyectados y las metricas de la ultima estimacion (modelo, tokens, tiempos y motivo de fin).

## Tests

Desde `estimator/`:

```bash
uv sync
uv run pytest
```

Si no tienes `.env` (por ejemplo, en CI), pasa una clave ficticia:

```bash
LLM_PROVIDER=openai OPENAI_API_KEY=dummy-key uv run pytest
```

Los tests no hacen llamadas reales al LLM ni gastan tokens, sea cual sea el proveedor de tu `.env`:

- **Tests del endpoint** (`test_estimate_endpoint.py`): cada test se ejecuta dos veces, una con OpenAI y otra con Anthropic. Fijan el proveedor dentro del propio test y simulan la llamada a los dos.
- **Tests del streaming** (`test_stream_estimation.py`): usan clientes falsos de OpenAI y Anthropic y tambien fijan el proveedor dentro del test.
- **Por que hace falta una clave, aunque sea ficticia:** el health check (`test_health.py`) carga la configuracion real, y esta exige una clave para el proveedor elegido. Las variables de la linea de comandos tienen prioridad sobre `.env`.
- **La interfaz Streamlit no tiene tests automaticos.** Para probarla, lanzala como se explica arriba.

## Estructura del proyecto

```
estimator/
├── app/
│   ├── main.py            # Aplicacion FastAPI, health check, CORS
│   ├── config.py           # Configuracion con Pydantic Settings
│   ├── routers/
│   │   └── estimations.py  # Endpoint POST /api/v1/estimate
│   ├── services/
│   │   └── llm_service.py  # Logica de negocio, llamadas al LLM
│   ├── schemas/
│   │   └── estimation.py   # Modelos Pydantic (request/response)
│   └── context/
│       └── examples.py     # Ejemplos de estimacion (contexto CAG)
├── tests/                  # Ver la seccion "Tests"
│   ├── test_estimate_endpoint.py  # Endpoint POST /api/v1/estimate (OpenAI y Anthropic)
│   ├── test_stream_estimation.py  # Streaming del LLM (OpenAI y Anthropic)
│   ├── test_evaluation.py         # Evaluacion estructural de la estimacion
│   ├── test_examples_format.py    # Formatos de los ejemplos CAG
│   └── test_health.py             # Health check
├── streamlit_app.py        # Interfaz de chat con streaming (Streamlit)
├── Dockerfile              # Build multi-stage con uv
├── docker-compose.yml      # Configuracion para desarrollo local
└── pyproject.toml          # Dependencias y configuracion
```

## Documentacion interactiva

Con el servicio corriendo, accede a la documentacion Swagger UI en:

- **Swagger UI:** [http://localhost:8000/docs](http://localhost:8000/docs)
- **ReDoc:** [http://localhost:8000/redoc](http://localhost:8000/redoc)

---

> Este proyecto forma parte del **Master en AI Engineering** y servira como base para evolucionar hacia una arquitectura RAG con base de datos vectorial en modulos posteriores.
