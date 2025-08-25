# GitHub RAG Assistant

A production-ready Retrieval-Augmented Generation (RAG) system that transforms your GitHub repositories into an intelligent knowledge base. Ask natural language questions about your codebase and receive accurate answers with direct citations to source files and code snippets.

## 🎯 Project Purpose

Modern software projects grow complex quickly - documentation becomes outdated, codebases expand beyond human memory, and finding specific implementations becomes time-consuming. This project solves these challenges by:

- **Centralizing Knowledge**: Indexes all your GitHub repos (READMEs, docs, code, configs) into a searchable vector database
- **Intelligent Q&A**: Uses OpenAI's latest models to understand context and provide precise answers
- **Source Citations**: Every answer includes references to exact file paths and code snippets
- **Real-time Updates**: Re-ingest repos to keep knowledge current as code evolves
- **Private & Secure**: Runs locally with your own OpenAI API key - no data leaves your control

**Perfect for**: Understanding unfamiliar repositories, finding implementations, answering "how do I..." questions, onboarding new team members, and maintaining up-to-date project knowledge.

## 🚀 Features

- **FastAPI Backend**: High-performance API with streaming responses
- **Modular RAG Pipeline**: LangChain components for chunking, embeddings, and retrieval
- **Vector Database**: Local FAISS storage with optional Weaviate integration
- **GitHub Integration**: Clone repos, parse documents, and list user/org repositories
- **Modern UI**: Next.js chat interface with streaming, Markdown rendering, and model controls
- **Dockerized**: One-command deployment with docker-compose
- **Production Ready**: Error handling, logging, and scalable architecture

## 🛠 Tech Stack

### Backend
- **Python 3.11**: Core runtime
- **FastAPI**: Web framework with automatic API docs
- **LangChain**: RAG pipeline components (text splitting, vector stores)
- **OpenAI SDK**: GPT models for chat and embeddings
- **FAISS**: Local vector similarity search
- **GitPython**: Repository cloning and management
- **Uvicorn**: ASGI server

### Frontend
- **Next.js 14**: React framework with SSR
- **React 18**: UI components and hooks
- **React Markdown**: Markdown rendering in chat
- **TypeScript**: Type safety

### Infrastructure
- **Docker**: Containerization
- **Docker Compose**: Multi-service orchestration
- **Weaviate** (optional): Alternative vector database

## 📁 Project Structure

```
rag-github-assistant/
├── backend/
│   ├── main.py              # FastAPI app and endpoints
│   ├── rag_pipeline.py      # RAG logic and LLM integration
│   ├── github_loader.py     # Repository cloning and parsing
│   ├── db/                  # Vector database integrations
│   ├── requirements.txt     # Python dependencies
│   └── Dockerfile          # Backend container
├── frontend/
│   ├── pages/index.tsx     # Chat UI component
│   ├── package.json        # Node dependencies
│   └── Dockerfile          # Frontend container
├── docker-compose.yml      # Service orchestration
├── .env.example           # Environment template
└── README.md              # This file
```

## 📋 Prerequisites

Before starting, ensure you have:

1. **Docker & Docker Compose** installed and running
2. **OpenAI API Key** with access to:
   - Chat models (gpt-4o-mini, gpt-4o, etc.)
   - Embedding models (text-embedding-3-small)
3. **GitHub Token** (optional but recommended for:
   - Higher API rate limits
   - Access to private repositories
   - Listing user/org repositories

## ⚙️ Configuration

### 1. Environment Setup

Create a `.env` file in the project root:

```bash
# Required: OpenAI Configuration
OPENAI_API_KEY=sk-your-openai-api-key-here
OPENAI_MODEL=gpt-4o-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small

# Vector Database (choose one)
VECTOR_DB=faiss                    # Local FAISS (default)
# VECTOR_DB=weaviate               # Remote Weaviate

# Storage Configuration
STORAGE_DIR=./backend/storage

# Weaviate Configuration (if using Weaviate)
WEAVIATE_HOST=weaviate
WEAVIATE_PORT=8080
WEAVIATE_SCHEME=http
WEAVIATE_INDEX=GithubDocs

# Frontend Configuration
NEXT_PUBLIC_BACKEND_URL=http://localhost:8000

# Optional: GitHub Configuration
GITHUB_TOKEN=ghp-your-github-token-here

# Optional: RAG Pipeline Tuning
CHUNK_SIZE=1200
CHUNK_OVERLAP=150
```

### 2. Start Services

```bash
# Build and start all services
docker-compose up --build

# Or run in background
docker-compose up --build -d
```

Services will be available at:
- **Backend API**: http://localhost:8000
- **Frontend UI**: http://localhost:3000
- **Weaviate** (if enabled): http://localhost:8080
- **API Documentation**: http://localhost:8000/docs

## 🔄 Usage

### 1. Ingest Repositories

#### Single Repository
```bash
curl -X POST http://localhost:8000/ingest \
  -H 'Content-Type: application/json' \
  -d '{
    "repos": ["https://github.com/username/repo-name.git"],
    "branch": "main"
  }'
```

#### All Repositories for User/Organization
```bash
curl -X POST http://localhost:8000/ingest_owner \
  -H 'Content-Type: application/json' \
  -d '{
    "owner": "your-username",
    "owner_type": "user",
    "include_forks": false,
    "visibility": "all"
  }'
```

### 2. Ask Questions

#### Web Interface
Open http://localhost:3000 and use the chat interface with:
- Streaming responses
- Markdown rendering
- Source citations
- Model/temperature controls

#### API Endpoints

**Standard Query**:
```bash
curl -X POST http://localhost:8000/query \
  -H 'Content-Type: application/json' \
  -d '{
    "question": "How do I run tests?",
    "top_k": 5,
    "temperature": 0.1
  }'
```

**Streaming Query** (Server-Sent Events):
```bash
curl -X POST http://localhost:8000/query_stream \
  -H 'Content-Type: application/json' \
  -H 'Accept: text/event-stream' \
  -d '{
    "question": "Explain the authentication system",
    "top_k": 6,
    "temperature": 0.1
  }'
```

### 3. Monitor Health

```bash
curl http://localhost:8000/health
```

Response shows:
- Service status
- Vector database type
- Number of indexed documents

## 🔧 Advanced Configuration

### Model Selection
- Change models via `.env` or UI controls
- Supported: gpt-4o-mini, gpt-4o, gpt-4.1-mini
- Embedding models: text-embedding-3-small, text-embedding-ada-002

### Chunking Strategy
Adjust document splitting for your content:
```bash
CHUNK_SIZE=1200      # Characters per chunk
CHUNK_OVERLAP=150    # Overlap between chunks
```

### File Filtering
The system automatically includes:
- Documentation: `.md`, `.markdown`, `.rst`, `.txt`
- Code: `.py`, `.js`, `.ts`, `.tsx`, `.jsx`, `.go`, `.java`, `.rb`, `.rs`, `.c`, `.cpp`, `.cs`
- Configs: `.yml`, `.yaml`, `.toml`, `.json`, `.sh`

Excludes: `.git`, `node_modules`, `dist`, `build`, `out`, `.next`

## 🚀 Production Deployment

### Scaling Considerations
- **Vector DB**: For large datasets, consider Weaviate or Pinecone
- **Memory**: FAISS loads entire index into memory
- **Storage**: Monitor `backend/storage/faiss` directory size
- **Rate Limits**: Use GitHub token for higher API limits

### Security
- Keep `.env` secure and never commit API keys
- Consider adding authentication to endpoints
- Use HTTPS in production
- Monitor OpenAI API usage and costs

### Monitoring
- Check `/health` endpoint regularly
- Monitor container logs: `docker-compose logs -f`
- Track document count and ingestion success

## 🔍 Troubleshooting

### Common Issues

**500 Error on /query**
- Verify `OPENAI_API_KEY` is set correctly
- Check model availability in your OpenAI account
- Review backend logs: `docker-compose logs backend`

**No Answers Generated**
- Check document count: `curl http://localhost:8000/health`
- If 0 documents, run repository ingestion
- Add `GITHUB_TOKEN` for rate limit issues

**Port Conflicts**
- Change ports in `docker-compose.yml`
- Check for existing services on 8000/3000/8080

**Slow Performance**
- Reduce `CHUNK_SIZE` for faster processing
- Use smaller embedding models
- Consider Weaviate for large datasets

### Debug Commands

```bash
# View service logs
docker-compose logs -f backend
docker-compose logs -f frontend

# Check container status
docker-compose ps

# Restart specific service
docker-compose restart backend

# Rebuild after code changes
docker-compose build backend && docker-compose up -d
```

## 🔮 Extending the Project

### Adding New Vector Databases
1. Create new class in `backend/db/`
2. Implement required methods (load, save, search)
3. Update `rag_pipeline.py` to support new backend
4. Add configuration options

### Custom Authentication
1. Add auth middleware to FastAPI
2. Implement API key or OAuth flow
3. Protect sensitive endpoints
4. Add user management if needed

### CI/CD Integration
1. Create GitHub Action for automatic ingestion
2. Schedule periodic re-indexing
3. Add health checks and monitoring
4. Implement automated testing

### Custom Prompts
Modify system and user prompts in `rag_pipeline.py`:
```python
system_prompt = "Your custom system prompt here..."
user_prompt = f"Question: {question}\n\nContext:\n{context}\n\nAnswer:"
```

## 📄 License

MIT License - see LICENSE file for details.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📞 Support

For issues and questions:
1. Check the troubleshooting section
2. Review backend logs
3. Open an issue with detailed error information
4. Include your configuration (without sensitive keys)

---

**Built with ❤️ for developers who want to understand their codebases better.**
