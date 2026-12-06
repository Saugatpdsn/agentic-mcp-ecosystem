
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")
model_name = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

if not api_key:
    raise ValueError("GOOGLE_API_KEY is missing from .env")

print("Testing Gemini...")
print("Model:", model_name)
print("API key loaded:", bool(api_key))

try:
    model = ChatGoogleGenerativeAI(
        model=model_name,
        timeout=30,
        max_retries=0,
    )

    response = model.invoke(
        "Reply with exactly: Gemini connection successful."
    )

    print("\nSUCCESS!")
    print(response.content)

except Exception as error:
    print("\nGEMINI TEST FAILED")
    print("Error type:", type(error).__name__)
    print("Error:", str(error))
