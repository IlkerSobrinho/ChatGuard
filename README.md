# ChatGuard API

API desenvolvida em FastAPI para interceptação, auditoria e moderação de mensagens em tempo real em chats de entrega e mensageria (foco em cenários de e-commerce e delivery). O sistema utiliza uma abordagem híbrida combinando Processamento de Linguagem Natural (TF-IDF) com um modelo de Machine Learning (`Random Forest`) e regras heurísticas para detectar tentativas de golpe, phishing e engenharia social.

## 🚀 Tecnologias Utilizadas

- **Python 3.12+**
- **FastAPI** (Framework web assíncrono para criação da API REST)
- **Scikit-Learn** (Vetorização TF-IDF e Classificador Random Forest)
- **SciPy** (Manipulação de matrizes esparsas para junção de features)
- **Uvicorn** (Servidor ASGI)

## ⚙️ Como Executar o Projeto Localmente

1. Clone o repositório e acesse a pasta:
   ```bash
   git clone https://github.com/IlkerSobrinho/ChatGuard.git
   cd ChatGuard
   ```

2. Crie e ative um ambiente virtual:
   ```bash
   python -m venv .venv
   # No Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   # No Linux/macOS:
   source .venv/bin/activate
   ```

3. Instale as dependências:
   ```bash
   pip install -r requirements.txt
   ```

4. Inicie o servidor localmente:
   ```bash
   uvicorn main:app --reload
   ```

A API estará rodando em `http://127.0.0.1:8000`. Você pode acessar a documentação interativa (Swagger UI) diretamente em **`http://127.0.0.1:8000/docs`**.

## 🔌 Exemplo de Uso (Endpoint de Auditoria)

**POST** `/audit-chat`

**Payload (JSON):**
```json
{
  "sender": "driver",
  "message": "Faz um pix de 20 reais para liberar a entrega."
}
```

**Resposta da API:**
```json
{
  "status": "success",
  "sender": "driver",
  "message": "Faz um pix de 20 reais para liberar a entrega.",
  "classification": "Phishing/Golpe",
  "confidence_score": "74.0%",
  "recommended_action": "BLOCK_AND_ALERT",
  "security_flags": {
    "has_external_link": false,
    "has_financial_demand": true
  }
}
```

## 👨‍💻 Desenvolvedor

- **Ilker Sobrinho**