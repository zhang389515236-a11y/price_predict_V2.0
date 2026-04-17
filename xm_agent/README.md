# XM Agent

AI Agent system with MCP integration.

## Project Structure

```
.
├── src/
│   ├── agents/          # Agent core logic
│   ├── common/          # Common utilities
│   ├── config/          # Configuration
│   ├── graph/           # Graph structures
│   ├── llms/            # LLM integrations
│   ├── prompts/         # Prompt templates
│   ├── server/          # Server modules
│   └── utils/           # Utility functions
├── tests/               # Test files
└── main.py             # Application entry point
```

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Configure environment:
```bash
cp .env.example .env
# Edit .env with your settings
```

3. Run the application:
```bash
python main.py
```

## Development

- Python 3.10+
- Uses uv for package management
