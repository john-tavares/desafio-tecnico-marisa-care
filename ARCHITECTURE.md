# Arquitetura do Sistema RAG

## 1) Diagrama do fluxo de dados

```mermaid
flowchart TD
    A[Arquivos .md em /data] --> B[Ingestao: MarkdownHeaderTextSplitter + RecursiveCharacterTextSplitter]
    B --> C[Embeddings: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2]
    C --> D[FAISS index em memoria]
    D --> E[FastAPI startup: RagService inicializado]

    U[POST /rag/query] --> G[Guardrail PII: regex CPF]
    G -->|bloqueado| H[HTTP 400]
    G -->|ok| I[Retrieval por similaridade + score_threshold]
    I --> J[Montagem de resposta mockada]
    J --> K[Resposta JSON: answer + chunks(score)]
    J --> L[Log estruturado: pergunta, chunks, resposta, latencia]
```

## 2) ADR (FAISS vs ChromaDB)

### Contexto
Precisávamos de um vetor store simples para rodar localmente, sem dependência de serviço externo, com inicialização no startup da API.

### Decisão
Usar **FAISS em memória**.

### Consequências
- Prós:
  - Baixa complexidade operacional.
  - Boa performance para datasets pequenos/médios.
  - Fácil integração com LangChain.
- Contras:
  - Sem persistência e features nativas de observabilidade/governança.
  - Escalabilidade e multi-tenant mais limitadas que bancos vetoriais gerenciados.

## 3) Como evoluir para produção real com LLM em nuvem

1. Separar ingestão em job assíncrono (pipeline ETL) com versionamento de índice.
2. Persistir vetores em banco vetorial gerenciado (ex.: Pinecone, Azure AI Search).
3. Substituir resposta mockada por LLM em nuvem com prompt template + citações de fonte.
4. Adicionar cache de embeddings e cache de resposta (por pergunta normalizada).
5. Implementar observabilidade: tracing por request, métricas de latência/recall/custo e logs com redaction.
6. Endurecer segurança: autenticação, rate limiting, validações avançadas de input, e políticas de retenção.
7. Adotar avaliação contínua: testes de regressão RAG e monitoramento de drift dos documentos.

## 4) Cenário onde eu não usaria IA

**Triagem com protocolo determinístico fechado** (regras clínicas totalmente definidas, sem ambiguidade), por exemplo cálculo de prioridade com tabela fixa.

Motivo:
- Regras explícitas entregam previsibilidade, auditabilidade e menor risco regulatório.
- IA adicionaria custo, variabilidade e complexidade sem ganho proporcional de qualidade nesse caso.
