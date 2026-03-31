# Desafio Técnico - Marisa.Care

Desafio Técnico com pipeline RAG (ingestao de Markdown, embeddings, retrieval com threshold, guardrail de PII e logs de query).

## Como rodar

```bash
docker compose up -d
```

A API fica disponivel em `http://localhost:8000` e a documentação em `http://localhost:8000/docs`.

## Como executar testes

```bash
pytest -q
```

## O que eu mudaria com mais tempo

Iniciaria o modulo 1 de ML, que não consegui iniciar.
