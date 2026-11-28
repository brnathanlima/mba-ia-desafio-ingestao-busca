# Ingestão e Busca Semântica com LangChain e Postgres

Sistema de RAG (Retrieval-Augmented Generation) via linha de comando: um PDF é dividido em chunks, convertido em embeddings e armazenado no PostgreSQL com pgVector. Depois, um chat no terminal responde perguntas usando **apenas** o conteúdo do PDF.

## Como funciona

**Ingestão** (`src/ingest.py`)

1. Carrega o PDF com `PyPDFLoader` (uma página por documento).
2. Divide o texto em chunks de 1000 caracteres com overlap de 150 (`RecursiveCharacterTextSplitter`).
3. Gera os embeddings com `OpenAIEmbeddings` e grava no Postgres com `PGVector`.
4. Cada chunk recebe um ID determinístico (`<coleção>-<índice>`), então rodar a ingestão de novo atualiza os registros em vez de duplicá-los.

**Busca** (`src/search.py`)

- `search_prompt()` monta uma chain LCEL: busca os 10 chunks mais relevantes (`similarity_search_with_score`, `k=10`) → preenche o prompt → chama a LLM (`ChatOpenAI`, `temperature=0`) → devolve a resposta como texto.

**Chat** (`src/chat.py`)

- Loop no terminal que lê a pergunta, invoca a chain e mostra a resposta. Digite `sair` (ou use Ctrl+C / Ctrl+D) para encerrar.

## Pré-requisitos

- Python 3.12+
- Docker e Docker Compose
- Uma API key da OpenAI

## Como executar

### 1. Clonar o repositório e criar o ambiente virtual

```bash
git clone https://github.com/brnathanlima/mba-ia-desafio-ingestao-busca.git
cd mba-ia-desafio-ingestao-busca

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configurar as variáveis de ambiente

Copie o template e preencha os valores:

```bash
cp .env.example .env
```

| Variável | Descrição | Exemplo |
|---|---|---|
| `OPENAI_API_KEY` | Sua API key da OpenAI | `sk-...` |
| `OPENAI_EMBEDDING_MODEL` | Modelo de embeddings | `text-embedding-3-small` |
| `OPENAI_LLM_MODEL` | Modelo de chat usado para responder | `gpt-5-nano` |
| `DATABASE_URL` | Conexão com o Postgres do `docker-compose.yml` | `postgresql+psycopg://postgres:postgres@localhost:5432/rag` |
| `PG_VECTOR_COLLECTION_NAME` | Nome da coleção de vetores | `pdf_documents` |
| `PDF_PATH` | Caminho do PDF, relativo à raiz do projeto | `document.pdf` |

> As variáveis `GOOGLE_*` só são necessárias se você usar Gemini; esta implementação usa OpenAI.

### 3. Subir o banco de dados

```bash
docker compose up -d
```

### 4. Executar a ingestão do PDF

Execute a partir da raiz do projeto (o `PDF_PATH` é relativo a ela):

```bash
python src/ingest.py
```

Para conferir se os vetores foram gravados:

```bash
docker exec postgres_rag psql -U postgres -d rag -c \
  "SELECT c.name, count(*) FROM langchain_pg_embedding e JOIN langchain_pg_collection c ON c.uuid = e.collection_id GROUP BY c.name;"
```

Com o `document.pdf` fornecido, o resultado esperado é **67** chunks.

### 5. Rodar o chat

```bash
python src/chat.py
```

Exemplo:

```
Faça sua pergunta:
PERGUNTA: Qual o faturamento da Alfa Energia S.A.?
RESPOSTA: R$ 722.875.391,46

PERGUNTA: Qual a capital da França?
RESPOSTA: Não tenho informações necessárias para responder sua pergunta.

PERGUNTA: sair
Chat encerrado.
```

## Observações e limitações

- **Troca de modelo de embeddings:** a dimensão dos vetores é fixada na primeira ingestão. Se você trocar `OPENAI_EMBEDDING_MODEL`, apague a coleção (ou o volume com `docker compose down -v`) e rode a ingestão novamente.
- **Perguntas agregadas** (ex.: "qual empresa tem o maior faturamento?") não são bem respondidas: a LLM só enxerga os 10 chunks mais similares à pergunta, não o documento inteiro. É uma limitação da abordagem de RAG com `k=10`, não do código.
- **Nomes parecidos:** o PDF tem várias empresas com nomes semelhantes (ex.: "Alfa Energia Holding" e "Alfa Energia S.A."). Use o nome completo na pergunta para respostas mais precisas.

---

## Enunciado do desafio

### Objetivo

Você deve entregar um software capaz de:

- Ingestão: Ler um arquivo PDF e salvar suas informações em um banco de dados PostgreSQL com extensão pgVector.
- Busca: Permitir que o usuário faça perguntas via linha de comando (CLI) e receba respostas baseadas apenas no conteúdo do PDF.

### Exemplo no CLI

Faça sua pergunta:

```
PERGUNTA: Qual o faturamento da Empresa SuperTechIABrazil?
RESPOSTA: O faturamento foi de 10 milhões de reais.

---

Perguntas fora do contexto:

PERGUNTA: Quantos clientes temos em 2024?
RESPOSTA: Não tenho informações necessárias para responder sua pergunta.
```

### Tecnologias obrigatórias

- Linguagem: Python
- Framework: LangChain
- Banco de dados: PostgreSQL + pgVector
- Execução do banco de dados: Docker & Docker Compose (docker-compose fornecido no repositório de exemplo)

### Pacotes recomendados

- Split: `from langchain_text_splitters import RecursiveCharacterTextSplitter`
- Embeddings (OpenAI): `from langchain_openai import OpenAIEmbeddings`
- Embeddings (Gemini): `from langchain_google_genai import GoogleGenerativeAIEmbeddings`
- PDF: `from langchain_community.document_loaders import PyPDFLoader`
- Ingestão: `from langchain_postgres import PGVector`
- Busca: `similarity_search_with_score(query, k=10)`

### OpenAI

- Crie uma API Key da OpenAI.
- Você vai precisar de um modelo de embeddings e de um modelo de LLM para responder. Consulte a documentação oficial da OpenAI para ver os modelos disponíveis.

### Gemini

- Crie uma API Key da Google.
- Você vai precisar de um modelo de embeddings e de um modelo de LLM para responder. Consulte a documentação oficial do Google para ver os modelos disponíveis.

Os limites de requisições gratuitas dos modelos podem mudar com frequência. Para informações atualizadas, consulte a documentação oficial do Google.

### Escolha dos modelos

Este desafio não fixa modelos. Nomes e versões mudam com frequência e alguns são descontinuados, então faz parte do desafio consultar a documentação oficial do provedor que você escolher, ver quais modelos estão disponíveis no momento e selecionar os que atendem ao objetivo. Para o volume deste desafio, os modelos mais leves e baratos de cada provedor são suficientes.

Atenção: modelos de embedding diferentes geram vetores com dimensões diferentes. A tabela de vetores é criada na primeira ingestão, já com a dimensão do modelo que você escolheu. Se você trocar de modelo de embeddings depois disso, a ingestão passa a falhar por incompatibilidade de dimensão. Nesse caso é responsabilidade sua apagar a collection existente (ou o volume do banco) e refazer a ingestão do zero com o novo modelo.

### Requisitos

#### 1. Ingestão do PDF

- O PDF deve ser dividido em chunks de 1000 caracteres com overlap de 150.
- Cada chunk deve ser convertido em embedding.
- Os vetores devem ser armazenados no banco de dados PostgreSQL com pgVector.

#### 2. Consulta via CLI

Criar um script Python para simular um chat no terminal.

Passos ao receber uma pergunta:

- Vetorizar a pergunta.
- Buscar os 10 resultados mais relevantes (k=10) no banco vetorial.
- Montar o prompt e chamar a LLM.
- Retornar a resposta ao usuário.

Prompt a ser utilizado:

```
CONTEXTO:
{resultados concatenados do banco de dados}

REGRAS:
- Responda somente com base no CONTEXTO.
- Se a informação não estiver explicitamente no CONTEXTO, responda:
  "Não tenho informações necessárias para responder sua pergunta."
- Nunca invente ou use conhecimento externo.
- Nunca produza opiniões ou interpretações além do que está escrito.

EXEMPLOS DE PERGUNTAS FORA DO CONTEXTO:
Pergunta: "Qual é a capital da França?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Quantos clientes temos em 2024?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Você acha isso bom ou ruim?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

PERGUNTA DO USUÁRIO:
{pergunta do usuário}

RESPONDA A "PERGUNTA DO USUÁRIO"
```

### Estrutura obrigatória do projeto

Faça um fork do repositório para utilizar a estrutura abaixo: https://github.com/devfullcycle/mba-ia-desafio-ingestao-busca

```
├── docker-compose.yml
├── requirements.txt      # Dependências
├── .env.example          # Template das variáveis de ambiente
├── src/
│   ├── ingest.py         # Script de ingestão do PDF
│   ├── search.py         # Script de busca
│   ├── chat.py           # CLI para interação com usuário
├── document.pdf          # PDF para ingestão
└── README.md             # Instruções de execução
```

### VirtualEnv para Python

Crie e ative um ambiente virtual antes de instalar dependências:

```
python3 -m venv venv
source venv/bin/activate
```

### Ordem de execução

1. Subir o banco de dados:

```
docker compose up -d
```

2. Executar ingestão do PDF:

```
python src/ingest.py
```

3. Rodar o chat:

```
python src/chat.py
```

### Entregável

Repositório público no GitHub contendo todo o código-fonte e README com instruções claras de execução do projeto.