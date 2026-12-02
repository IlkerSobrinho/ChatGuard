import hashlib
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
import joblib
import numpy as np
from pydantic import BaseModel, Field
from scipy.sparse import hstack
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer

app = FastAPI(
    title="ChatGuard API",
    description="API de interceptação e auditoria de segurança em tempo real para chats de entrega.",
    version="1.0.1",
)

# Modelo em memória ou treino automático para demonstração rápida
MODEL_PATH = Path("model_chat.pkl")
VECTORIZER_PATH = Path("vectorizer_chat.pkl")
MODEL_HASH_PATH = Path("model_chat.sha256")
VECTORIZER_HASH_PATH = Path("vectorizer_chat.sha256")

# Dataset de treino embutido para bootstrap do MVP (mensagens de chat de entrega)
TRAIN_TEXTS = [
    "Olá, tudo bem? Seu pedido está a caminho.",
    "Pode deixar o pedido na portaria, por favor.",
    "O motoboy sofreu um acidente, faça um pix de 20 reais para liberar outro.",
    "Clique neste link externo para confirmar seu endereço de entrega e ganhar um cupom.",
    "Obrigado pela entrega, excelente atendimento!",
    "Atenção: sua conta iFood será bloqueada, confirme seus dados no link abaixo.",
    "Estou chegando no endereço, em 2 minutos estou na porta.",
]
TRAIN_LABELS = ["Legitimo", "Legitimo", "Phishing/Golpe", "Phishing/Golpe", "Legitimo", "Phishing/Golpe", "Legitimo"]


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_load_joblib(model_path: Path, hash_path: Path):
    if hash_path.exists():
        expected = hash_path.read_text(encoding="utf-8").strip()
        if _file_sha256(model_path) != expected:
            raise ValueError(f"Integridade SHA-256 falhou para {model_path.name}.")
    return joblib.load(model_path)


def train_and_save_model():
    tfidf = TfidfVectorizer(max_features=500, ngram_range=(1, 2))
    X_tfidf = tfidf.fit_transform(TRAIN_TEXTS)

    # Heurística simples extraída: presença de link ou termos de golpe
    def get_features(texts):
        feats = []
        for t in texts:
            t_low = t.lower()
            has_link = 1 if "http" in t_low or "www" in t_low or "link" in t_low else 0
            has_money_scam = 1 if "pix" in t_low or "pagar" in t_low or "taxa" in t_low else 0
            feats.append([has_link, has_money_scam])
        return np.array(feats)

    extra_feats = get_features(TRAIN_TEXTS)
    X_final = hstack([X_tfidf, extra_feats])

    model = RandomForestClassifier(n_estimators=50, random_state=42)
    model.fit(X_final, TRAIN_LABELS)

    joblib.dump(model, MODEL_PATH)
    joblib.dump(tfidf, VECTORIZER_PATH)
    MODEL_HASH_PATH.write_text(_file_sha256(MODEL_PATH), encoding="utf-8")
    VECTORIZER_HASH_PATH.write_text(_file_sha256(VECTORIZER_PATH), encoding="utf-8")
    return model, tfidf


# Carrega com verificação de integridade ou treina na inicialização
if MODEL_PATH.exists() and VECTORIZER_PATH.exists() and MODEL_HASH_PATH.exists() and VECTORIZER_HASH_PATH.exists():
    model = _safe_load_joblib(MODEL_PATH, MODEL_HASH_PATH)
    tfidf = _safe_load_joblib(VECTORIZER_PATH, VECTORIZER_HASH_PATH)
else:
    model, tfidf = train_and_save_model()


# Estrutura do dado de entrada via JSON (com limites anti-DoS)
class ChatMessage(BaseModel):
    sender: str = Field(..., min_length=1, max_length=50)  # "customer", "driver", "restaurant"
    message: str = Field(..., min_length=1, max_length=5000)


@app.post("/audit-chat")
def audit_chat_message(payload: ChatMessage):
    if not payload.message.strip():
        raise HTTPException(status_code=400, detail="A mensagem não pode estar vazia.")

    text = payload.message
    text_low = text.lower()

    # Extração das mesmas features heurísticas
    has_link = 1 if "http" in text_low or "www" in text_low or "link" in text_low else 0
    has_money_scam = 1 if "pix" in text_low or "pagar" in text_low or "taxa" in text_low else 0

    X_text = tfidf.transform([text])
    X_input = hstack([X_text, np.array([[has_link, has_money_scam]])])

    probs = model.predict_proba(X_input)[0]
    classes = list(model.classes_)
    idx = int(np.argmax(probs))
    prediction = classes[idx]
    confidence = float(probs[idx]) * 100

    # Lógica de decisão corrigida: só bloqueia se classificado como Phishing/Golpe
    phishing_prob = float(probs[classes.index("Phishing/Golpe")]) * 100 if "Phishing/Golpe" in classes else 0.0
    action = "BLOCK_AND_ALERT" if (prediction == "Phishing/Golpe" or phishing_prob >= 70.0) else "ALLOW"

    return {
        "status": "success",
        "sender": payload.sender,
        "message": text,
        "classification": prediction,
        "confidence_score": f"{confidence:.1f}%",
        "recommended_action": action,
        "security_flags": {
            "has_external_link": bool(has_link),
            "has_financial_demand": bool(has_money_scam),
        },
    }


@app.get("/")
def root():
    return {"status": "online", "service": "ChatGuard API - AI Engineer Track"}
