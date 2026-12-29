## What we're building

A fastapi application backend using a llm api as a service.

The app backend exposes two endpoints:
```text
Endpoint	                Purpose
POST /api/v1/chat	        Send a prompt and receive a complete response
POST /api/v1/chat/stream	Receive the generated response incrementally
```
We'll also expose:
```text
GET /health
```
This checks whether the application process is running. It will not perform a live check against the model provider.

## Recommended Architecture
```mermaid
flowchart TD
    A["React / React Native"]
    B["FastAPI Route"]
    C["Pydantic Schemas"]
    D["Chat Service"]
    E["LLM Provider Interface"]
    F["OpenAI Provider Implementation"]
    G["OpenAI Responses API"]
    H["Provider Response"]
    I["Application Response"]

    A --> B
    B <--> C
    B --> D
    D --> E
    E --> F
    F --> G
    G --> H
    H --> F
    F --> E
    E --> D
    D --> I
    I --> B
    B --> A
```
Let's understand each responsibility.
```text
Component	                Responsibility

API routes	                Handle HTTP requests and responses
Schemas         	        Validate request and response structures
Services	                Contain application-level AI logic
Provider interface	        Define the contract for model integrations
Provider implementation	    Handle provider-specific SDK calls
Configuration	            Manage credentials and model settings
Main application	        Initialise resources and register routes
```
This gives us a maintainable foundation.

## Why use a provider interface?

Imagine you initially use OpenAI, but later decide to introduce another provider.
You should not need to rewrite your FastAPI endpoints or all your application services.
Instead, implement another provider that satisfies the same interface.

For example:
```text
providers/
    base.py
    openai_provider.py
    another_provider.py
```
Your application service interacts with the provider interface.
The actual implementation can be changed through configuration or dependency injection.
This is an application of dependency inversion and the adapter pattern.
We are not building all provider integrations in this module. We are establishing the architecture that makes them possible.

## Project Structure
```text
ai-engineering-lab6-fastapi-llm-api/
│
├── .venv/
├── .env
├── .env.example
├── .gitignore
├── pyproject.toml
│
├── src/
│   │
│   ├── __init__.py
│   │
│   ├── main.py
│   │
│   ├── api/
│   │   ├── __init__.py
│   │   └── routes/
│   │       ├── __init__.py
│   │       └── chat.py
│   │
│   ├── core/
│   │   ├── __init__.py
│   │   └── config.py
│   │
│   ├── schemas/
│   │   ├── __init__.py
│   │   └── chat.py
│   │
│   ├── providers/
│   │   ├── __init__.py
│   │   ├── base.py
    |   ├── factory.py
    |   ├── gemini_provider.py
│   │   └── openai_provider.py
│   │
│   └── services/
│       ├── __init__.py
│       └── chat_service.py
│
└── README.md
```
This is deliberately more structured than a single-file demonstration.

We're separating:
- HTTP logic
- Application logic
- Provider integration
- Configuration
- Data contracts

## Dependencies

We're using uv as the package manager "as always 😁"

We're using:
```text
Dependency	        Responsibility

FastAPI	            REST API framework
Uvicorn	            ASGI application server
openai	            Official Python SDK
Pydantic	        Data validation
pydantic-settings	Environment-based configuration
python-dotenv	    Loads .env configuration files
```
