from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from scipy.sparse import hstack

app = FastAPI(
    title="ChatGuard API",
    description="API de interceptação e auditoria de segurança em tempo real para chats de entrega.",
    version="1.0.0"
)

# Modelo em memória ou treino automático para demonstração rápida
MODEL_PATH = "model_chat.pkl"
VECTORIZER_PATH = "vectorizer_chat.pkl"

# Dataset de treino embutido para bootstrap do MVP (mensagens de chat de entrega)
TRAIN_TEXTS = [
    "Olá, tudo bem? Seu pedido está a caminho.",
    "Pode deixar o pedido na portaria, por favor.",
    "O motoboy sofreu um acidente, faça um pix de 20 reais para liberar outro.",
    "Clique neste link externo para confirmar seu endereço de entrega e ganhar um cupom.",
    "Obrigado pela entrega, excelente atendimento!",
    "Atenção: sua conta iFood será bloqueada, confirme seus dados no link abaixo.",
    "Estou chegando no endereço, em 2 minutos estou na porta."
]
TRAIN_LABELS = ["Legitimo", "Legitimo", "Phishing/Golpe", "Phishing/Golpe", "Legitimo", "Phishing/Golpe", "Legitimo"]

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
    return model, tfidf

# Carrega ou treina na inicialização
if os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH):
    model = joblib.load(MODEL_PATH)
    tfidf = joblib.load(VECTORIZER_PATH)
else:
    model, tfidf = train_and_save_model()

# Estrutura do dado de entrada via JSON
class ChatMessage(BaseModel):
    sender: str # "customer", "driver", "restaurant"
    message: str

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
    classes = model.classes_
    idx = np.argmax(probs)
    prediction = classes[idx]
    confidence = float(probs[idx]) * 100
    
    # Lógica de decisão de segurança
    action = "ALLOW"
    if prediction == "Phishing/Golpe" or confidence > 70:
        action = "BLOCK_AND_ALERT"
        
    return {
        "status": "success",
        "sender": payload.sender,
        "message": text,
        "classification": prediction,
        "confidence_score": f"{confidence:.1f}%",
        "recommended_action": action,
        "security_flags": {
            "has_external_link": bool(has_link),
            "has_financial_demand": bool(has_money_scam)
        }
    }

@app.get("/")
def root():
    return {"status": "online", "service": "ChatGuard API - AI Engineer Track"}