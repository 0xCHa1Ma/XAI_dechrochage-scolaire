
import os
import requests
from dotenv import load_dotenv

load_dotenv(override=True)

api_key = os.getenv("GEMINI_API_KEY", "").strip()

if not api_key:
    raise ValueError("Clé API Gemini manquante.")

model = "gemini-3.5-flash-lite"

url = (
    "https://generativelanguage.googleapis.com"
    f"/v1beta/models/{model}:generateContent"
)

headers = {
    "x-goog-api-key": api_key,
    "Content-Type": "application/json"
}

payload = {
    "systemInstruction": {
        "parts": [
            {
                "text": (
                    "Tu es un assistant spécialisé "
                    "en intelligence artificielle explicable."
                )
            }
        ]
    },

    "contents": [
        {
            "role": "user",
            "parts": [
                {
                    "text": (
                        "Explique en deux phrases simples "
                        "la différence entre une prédiction "
                        "et une certitude."
                    )
                }
            ]
        }
    ],

    "generationConfig": {
        "temperature": 0.2
    }
}

response = requests.post(
    url,
    headers=headers,
    json=payload,
    timeout=60
)

print("HTTP status:", response.status_code)

if not response.ok:
    print(response.text)

response.raise_for_status()

result = response.json()

candidate = result["candidates"][0]

parts = candidate["content"]["parts"]

text = "".join(
    part.get("text", "")
    for part in parts
    if not part.get("thought", False)
)

print(f"\n--- {model} ---")
print(text)

print("\nInformations sur les tokens :")
print(result.get("usageMetadata", {}))
