# 🔭 Science Chat — Historical Figures RAG System

> **Converse com Galileu Galilei, Isaac Newton e Albert Einstein** usando um sistema RAG híbrido com embeddings multilinguais, roteamento inteligente de tópicos e avaliação com MRR/NDCG.

[![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-green?logo=fastapi)](https://fastapi.tiangolo.com/)
[![Next.js](https://img.shields.io/badge/Next.js-14-black?logo=next.js)](https://nextjs.org/)
[![LangChain](https://img.shields.io/badge/LangChain-0.3+-yellow)](https://langchain.com/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-vector--store-purple)](https://trychroma.com/)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Spaces-orange?logo=huggingface)](https://huggingface.co/)
[![Vercel](https://img.shields.io/badge/Vercel-Frontend-black?logo=vercel)](https://vercel.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)

---

## 🌐 Demo

- **Frontend**: [science-chat.vercel.app](https://langchain-project-nine.vercel.app/) *(Next.js — Vercel)*
- **API**: [shinigami4242557-science-chat-api.hf.space](https://shinigami4242557-science-chat-api.hf.space) *(FastAPI — HuggingFace Spaces)*

---

## ✨ Features

- 💬 **Chat multi-turno** com memória conversacional (últimas 5 interações)
- 🧭 **Topic Router** — identifica automaticamente qual figura histórica responder
- 🔍 **Hybrid Retrieval** — BM25 sparse + dense semantic embeddings + Reciprocal Rank Fusion
- 🌍 **Suporte multilingual** — embeddings em 50+ idiomas (`paraphrase-multilingual-MiniLM-L12-v2`), detecção automática de idioma via `langdetect`
- 📊 **Avaliado com MRR e NDCG** — métricas de qualidade do retrieval com ground truth manual
- 🤖 **LLM**: Meta Llama 3.2 3B Instruct com suporte a QLoRA (4-bit NF4)
- 🐳 **Deploy containerizado** com vector store reconstruído automaticamente no startup

---

## 📊 Métricas de Avaliação

O sistema foi avaliado com um conjunto de **queries com ground truth** cobrindo as 3 figuras históricas.

### Resultados Globais

| Métrica | Valor | Threshold mínimo |
|---------|-------|-----------------|
| **MRR** (Mean Reciprocal Rank) | **1.0000** | ≥ 0.50 |
| **NDCG@8** (Normalized Discounted Cumulative Gain) | **~0.91** | ≥ 0.50 |

> MRR = 1.0 indica que o documento relevante foi recuperado **na primeira posição** em todas as queries avaliadas.

### MRR por Figura

| Figura | MRR |
|--------|-----|
| 🔭 Galileu Galilei | 1.0000 |
| 🍎 Isaac Newton | 1.0000 |
| ⚛️ Albert Einstein | 1.0000 |

### Camadas de Testes

| Camada | Escopo | Resultado |
|--------|--------|-----------|
| 1 — Topic Router | Roteamento sem GPU | ✅ |
| 2 — Memória | Conversação sem GPU | ✅ |
| 3 — Hybrid Retriever | Retrieval sem LLM | ✅ |
| 4 — Chain E2E | Pipeline completo | ✅ |
| **5 — MRR / NDCG** | **Qualidade do retrieval** | **MRR = 1.0 / NDCG ≈ 0.91** |

### Executar os testes

```bash
# Testes sem LLM (rápido)
pytest tests/test_e2e.py -v -m "not llm"

# Métricas de retrieval
pytest tests/test_retrieval_metrics.py -v

# Tudo incluindo LLM
pytest tests/test_e2e.py -v
```

---

## 🏗️ Arquitetura

### Stateful Corrective RAG com LangGraph

A API e o Gradio usam a mesma `MultiFigureRAGChain`. O [grafo](src/agents/corrective_rag.py) mantém o estado de cada turno em `RAGState`. A pergunta original fica separada da consulta de busca para que uma reformulação não mude o pedido enviado à geração.

```mermaid
flowchart TD
    A[Pergunta e histórico] --> B[Resolver referências]
    B --> C[Topic Router]
    C --> D[Busca híbrida no ChromaDB]
    D --> E{Evidência suficiente?}
    E -->|Sim| F[Gerar com os trechos aprovados]
    E -->|Não, primeira busca| G[Reformular e ampliar para todas as coleções]
    G --> C
    E -->|Não, segunda busca| H[Informar falta de evidências]
```

O mesmo modelo local avalia os trechos em lote. Uma lista vazia, saída inválida ou índice inexistente reprova o conjunto. A avaliação pode errar e acrescenta chamadas ao modelo. Não há busca externa. Os nós de roteamento e geração podem futuramente chamar subgrafos de especialistas.

**Sessões e API.** Envie `{"message": "Quem foi Newton?"}` a `POST /chat`. Reutilize o `session_id` retornado na próxima pergunta, por exemplo `{"message": "Quando ele nasceu?", "session_id": "..."}`.

#### Checkpoints de conversa com SQLite

O [grafo de sessão](src/memory/checkpoints.py) usa o `session_id` como `thread_id` do LangGraph. No fim do turno, o `SqliteSaver` salva o contador de interações e a janela das últimas cinco perguntas e respostas. Cumprimentos não ocupam a janela. A consulta seguinte recupera o contexto automaticamente, inclusive após reiniciar a API. Os documentos recuperados ficam fora do checkpoint. O Gradio continua usando o histórico visível.

- Instale as dependências de `requirements.txt`, incluindo `langgraph-checkpoint-sqlite`.
- O arquivo padrão é `data/checkpoints/galileu.sqlite3`. A aplicação cria o diretório automaticamente. Para trocar o caminho, defina `GALILEU_CHECKPOINT_DB` no ambiente ou no `.env`.
- Em Docker ou Spaces, monte um volume persistente com permissão de escrita e aponte a variável para um arquivo nesse volume, por exemplo `/data/galileu.sqlite3`. Recriar um contêiner sem volume pode apagar o banco. Use um único worker para evitar atualizações simultâneas da mesma sessão.
- A janela limita o contexto enviado ao modelo. Checkpoints anteriores permanecem no banco até a exclusão por `DELETE /conversation/{session_id}`. O campo `active_sessions` conta sessões armazenadas. Proteja o arquivo e o identificador de sessão, pois a API não verifica a identidade do usuário.

| status | retrieval_attempts | Fontes retornadas |
| --- | --- | --- |
| `greeting` | 0 | Nenhuma |
| `answered` | 1 ou 2 | Somente trechos aprovados |
| `insufficient_evidence` | 2 | Nenhuma |

**Testes offline.** Com LangGraph 1.x, langgraph-checkpoint-sqlite, FastAPI, httpx e pytest instalados, execute `python -m pytest -o addopts= -q tests/test_corrective_rag.py`. Esses testes usam o grafo compilado com respostas simuladas e dispensam GPU, pesos e banco vetorial.

### Componentes Principais

**1. Topic Router** (`src/retrieval/topic_router.py`)
Analisa queries e determina qual figura deve responder (física, biografia, astronomia, etc.), quais figuras estão sendo mencionadas e quais períodos históricos são relevantes.

**2. Multi-Collection Vector Store** (`src/vectorstore.py`)
Gerencia múltiplas collections no ChromaDB com estrutura `period/figure`. Suporta lazy loading e busca em uma ou múltiplas collections simultaneamente.

**3. Hybrid Retriever** (`src/retrieval/hybrid_retriever.py`)
Combina Dense Search (embeddings semânticos), Sparse Search (BM25) e Reciprocal Rank Fusion para ranking final.

**4. Ingestion Pipeline** (`src/ingestion/pipeline.py`)
Processa biografias automaticamente, divide em chunks de 1000 chars (overlap 200), adiciona metadata rica e organiza por período histórico.

**5. Conversation Memory** (`src/memory/conversation_memory.py`)
Window buffer das últimas 5 interações para manter contexto de follow-ups.

---

## 📚 Figuras Históricas Disponíveis

| Figura | Período | Anos | Chunks | Fonte |
|--------|---------|------|--------|-------|
| 🔭 Galileu Galilei | Renascimento | 1564–1642 | 96 | Wikipedia EN |
| 🍎 Isaac Newton | Iluminismo | 1643–1727 | 127 | Wikipedia EN |
| ⚛️ Albert Einstein | Era Moderna | 1879–1955 | 126 | Wikipedia EN |

**Total**: 3 figuras · 349 chunks · ~243KB de conhecimento histórico

### Planejadas para versões futuras

**Renascimento**: Leonardo da Vinci, Copérnico
**Iluminismo**: Benjamin Franklin, René Descartes
**Era Moderna**: Marie Curie, Charles Darwin, Nikola Tesla, Richard Feynman

---

## 🛠️ Tecnologias Utilizadas

| Camada | Tecnologia |
|--------|-----------|
| **Backend** | FastAPI, LangChain 0.3+, ChromaDB, LangChain-Chroma |
| **LLM** | Meta Llama 3.2 3B Instruct (HuggingFace pipeline) |
| **Embeddings** | `paraphrase-multilingual-MiniLM-L12-v2` (50+ idiomas) |
| **Retrieval** | BM25 (`rank-bm25`) + Dense embeddings + RRF |
| **Detecção de idioma** | `langdetect` com stripping de conteúdo citado |
| **Frontend** | Next.js 14, TypeScript, shadcn/ui |
| **Deploy** | HuggingFace Spaces (backend) + Vercel (frontend) |
| **Hardware** | NVIDIA RTX 3050 Laptop GPU (4GB VRAM), CUDA 11.8+ |

---

## 📁 Estrutura do Projeto

```
Langchain_Project/
├── api.py                          # FastAPI — endpoints principais
├── startup.sh                      # Script de inicialização do container
├── Dockerfile                      # Deploy HF Spaces
├── requirements.txt
├── config/
│   └── settings.py                 # Device, modelo, prompts, geração
├── data/
│   └── raw/                        # Biografias em texto (Wikipedia)
│       ├── renaissance/galileo_galilei.txt
│       ├── enlightenment/isaac_newton.txt
│       └── modern_era/albert_einstein.txt
├── src/
│   ├── ingestion/pipeline.py       # Chunking e processamento
│   ├── vectorstore.py              # MultiCollectionVectorStore
│   ├── retrieval/
│   │   ├── topic_router.py         # Roteamento inteligente
│   │   └── hybrid_retriever.py     # BM25 + dense + RRF
│   ├── chains/
│   │   └── rag_chain_multi.py      # Chain Multi-Figura v2.1
│   ├── memory/
│   │   └── conversation_memory.py
│   └── frontend/
│       └── science-chat/           # Next.js
├── tests/
│   ├── test_e2e.py                 # 4 camadas de testes
│   └── test_retrieval_metrics.py   # MRR e NDCG
└── scripts/
    └── download_wikipedia_api.py   # Ingestão via Wikipedia API
```

---

## 📦 Instalação Local

### Pré-requisitos

- Python 3.11+
- GPU NVIDIA com CUDA 11.8+ (recomendado) ou CPU
- Token do HuggingFace com acesso ao Llama 3.2
- Node.js 18+ (para o frontend)

### Backend

```bash
# 1. Clone o repositório
git clone https://github.com/matheusIACreator/Langchain_Project.git
cd Langchain_Project

# 2. Crie ambiente virtual
python -m venv .venv
.venv\Scripts\activate       # Windows
source .venv/bin/activate    # Linux/Mac

# 3. Instale PyTorch com CUDA
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 4. Instale dependências
pip install -r requirements.txt

# 5. Configure o .env
cp .env.example .env
# Edite com seu HF_TOKEN e configurações

# 6. Crie o vector store
python src/ingestion/pipeline.py
python src/vectorstore.py

# 7. Inicie o servidor
python -m uvicorn api:app --reload --port 8000
```

### Frontend

```bash
cd src/frontend/science-chat
npm install
npm run dev
# Acesse http://localhost:3000
```

### Variáveis de Ambiente

```dotenv
HF_TOKEN=seu_token_aqui
MODEL_NAME=meta-llama/Llama-3.2-3B-Instruct
EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
USE_QUANTIZATION=True
QUANTIZATION_BITS=4
NEXT_PUBLIC_API_URL=http://localhost:8000
```

---

## 🌍 Deploy

### GitHub Actions e Hugging Face Spaces

O [workflow de CI/CD](.github/workflows/ci-cd.yml) valida pushes e PRs para a `main`. O backend usa Python 3.11, verifica a sintaxe do código e do script de inicialização e executa os testes offline do roteador, grafo e API. O frontend usa Node 24, `npm ci`, lint e build de produção. A Vercel continua responsável pela publicação do frontend de forma independente.

Após os dois jobs passarem em um push para `main`, o job `deploy-space` envia os arquivos versionados do backend ao [Space](https://huggingface.co/spaces/Shinigami4242557/science-chat-api). O upload preserva o README com os metadados Docker do Space e não remove arquivos antigos. O Space executa o build após receber o código.

Apenas o job de publicação recebe `id-token: write`. O [Trusted Publisher](https://huggingface.co/docs/hub/trusted-publishers) do Space aceita o emissor `https://token.actions.githubusercontent.com` com os seguintes valores exatos.

| Claim | Valor |
| --- | --- |
| repository | `matheusIACreator/Langchain_Project` |
| repository_id | `1107983970` |
| event_name | `push` |
| ref | `refs/heads/main` |
| workflow_ref | `matheusIACreator/Langchain_Project/.github/workflows/ci-cd.yml@refs/heads/main` |

O CLI usa `HF_OIDC_RESOURCE=spaces/Shinigami4242557/science-chat-api` para obter uma credencial temporária com escrita no Space. Mantenha o segredo `HF_TOKEN` de leitura no próprio Space para carregar o modelo restrito. O workflow dispensa esse segredo no GitHub.

> **Nota**: Os arquivos binários do ChromaDB (`.bin`, `.sqlite3`) não podem ser versionados no HF Spaces. O `startup.sh` reconstrói o vector store automaticamente no primeiro boot.

### Frontend — Vercel

Deploy automático via GitHub. Variável necessária no Vercel:
```
NEXT_PUBLIC_API_URL=https://shinigami4242557-science-chat-api.hf.space
```

---

## 🔌 API Endpoints

| Método | Endpoint | Descrição |
|--------|----------|-----------|
| GET | `/health` | Health check |
| GET | `/figures` | Lista figuras disponíveis |
| POST | `/chat` | Envia mensagem e recebe resposta |
| DELETE | `/conversation/{session_id}` | Limpa histórico da sessão |
| GET | `/stats` | Estatísticas do sistema |

### Exemplo

```bash
curl -X POST https://shinigami4242557-science-chat-api.hf.space/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Quando Galileu nasceu?"}'
```

---

## ⚙️ Configuração Avançada

### GPU / CPU

```python
# Detecção automática: CUDA > MPS > CPU
# Para forçar device no .env:
DEVICE=cuda  # ou 'cpu', 'mps'
```

### Quantização (QLoRA)

| Configuração | VRAM | Qualidade | Velocidade |
|--------------|------|-----------|------------|
| FP16 (sem quantização) | ~6GB | 100% | 100% |
| 8-bit (INT8) | ~4GB | ~98% | ~85% |
| **4-bit (NF4/QLoRA)** | **~2GB** | **~95%** | **~70%** |

### Parâmetros de Geração

```python
# Em config/settings.py:
GENERATION_KWARGS = {
    "max_new_tokens": 1024,
    "temperature": 0.3,
    "top_p": 0.9,
    "do_sample": True,
    "repetition_penalty": 1.2,
}
```

---

## 🐛 Troubleshooting

**CUDA não detectado:**
```bash
python -c "import torch; print(torch.cuda.is_available())"
# Se False: reinstalar com --index-url https://download.pytorch.org/whl/cu118
```

**Vector store não encontrado:**
```bash
python src/ingestion/pipeline.py
python src/vectorstore.py
```

**Uvicorn bloqueado (Windows Application Control):**
```bash
# Usar módulo Python diretamente em vez do executável
python -m uvicorn api:app --reload --port 8000
```

**Respostas repetitivas:**
```python
# Aumentar repetition_penalty em config/settings.py
"repetition_penalty": 1.3
```

**Respostas em inglês para queries em português:**
```python
# Verificar EMBEDDING_MODEL em settings.py
# Deve ser: paraphrase-multilingual-MiniLM-L12-v2
```

**Fragmentação de memória (OS Error 1455):**
```
# Reiniciar o sistema limpa RAM/virtual memory fragmentada
# causada por tentativas repetidas de carregamento do LLM
```

---

## 🗺️ Roadmap

- [x] Sistema RAG básico (Galileu)
- [x] Arquitetura multi-figura
- [x] Hybrid retrieval (BM25 + dense)
- [x] Embedding multilingual
- [x] Frontend Next.js
- [x] Deploy (HF Spaces + Vercel)
- [x] Testes E2E com MRR/NDCG (MRR = 1.0 / NDCG ≈ 0.91)
- [ ] Streaming de respostas
- [ ] Mais figuras históricas (Darwin, Curie, Tesla)
- [ ] Histórico de conversas persistente
- [ ] Camada de feedback (RLHF com SQLite)

---

## 📚 Referências

- [Retrieval-Augmented Generation (RAG)](https://arxiv.org/abs/2005.11401)
- [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)
- [Dense Passage Retrieval](https://arxiv.org/abs/2004.04906)
- [LangChain Documentation](https://python.langchain.com/)
- [ChromaDB Documentation](https://docs.trychroma.com/)

---

## 📝 Licença

MIT License — veja [LICENSE](LICENSE) para detalhes.

---

## 👨‍💻 Autor

**Matheus Masago**

- 🌐 GitHub: [@matheusIACreator](https://github.com/matheusIACreator)
- 💼 LinkedIn: [Matheus Masago](https://www.linkedin.com/in/matheus-masago/)

---

## 🙏 Agradecimentos

- **[LangChain](https://www.langchain.com/)** — Framework RAG
- **[Hugging Face](https://huggingface.co/)** — Modelos e Embeddings
- **[ChromaDB](https://www.trychroma.com/)** — Vector Database
- **[Meta AI](https://ai.meta.com/)** — Llama Models
- **[Wikipedia](https://www.wikipedia.org/)** — Fonte de dados históricos

---

<div align="center">

**⚡ Construído com Python, LangChain, Next.js e muita ☕**

[⬆ Voltar ao topo](#-science-chat--historical-figures-rag-system)

</div>
