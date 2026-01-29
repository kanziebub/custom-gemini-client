import json
import base64
import requests
from typing import Type, List, Optional
from pydantic import BaseModel


def load_image_base64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")
    

class FunctionTool(BaseModel):
    name: str
    description: str
    parameters: dict  # JSON schema


class Gemini:
    BASE_URL = "https://generativelanguage.googleapis.com/v1beta"

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.0-flash",
        system_prompt: str = "",
        context: Optional[List[str]] = None,
        tools: Optional[List[FunctionTool]] = None,
    ):
        self.api_key = api_key
        self.model = model
        self.system_prompt = system_prompt
        self.history = []               # chat memory
        self.context_blocks = context or []  # persistent context
        self.tools = tools or []        # pydantic FunctionTool list

    # -------------------------------------------------------------------------
    # INTERNAL API CALL
    # -------------------------------------------------------------------------
    def _request(self, payload: dict):
        url = f"{self.BASE_URL}/models/{self.model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }

        res = requests.post(url, headers=headers, json=payload)
        if res.status_code != 200:
            raise RuntimeError(f"Gemini API Error {res.status_code}: {res.text}")

        data = res.json()
        return data["candidates"][0]["content"]["parts"][0]["text"]
    
    def _raw_request(self, payload: dict):
        url = f"{self.BASE_URL}/models/{self.model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }

        res = requests.post(url, headers=headers, json=payload)
        if res.status_code != 200:
            raise RuntimeError(f"Gemini API Error {res.status_code}: {res.text}")

        return res.json()

    # -------------------------------------------------------------------------
    # BUILD CONTENTS (Gemini 1.5 format)
    # -------------------------------------------------------------------------
    def _build_contents(self, user_text=None, images=None):
        parts = []

        if self.system_prompt:
            parts.append({"text": self.system_prompt})

        for ctx in self.context_blocks:
            parts.append({"text": ctx})

        if user_text:
            parts.append({"text": user_text})

        if images:
            for img in images:
                parts.append({
                    "inline_data": {
                        "mime_type": "image/jpeg",
                        "data": img
                    }
                })

        return [{
            "role": "user",
            "parts": parts
        }]

    # -------------------------------------------------------------------------
    # 1. SIMPLE TEXT GENERATION
    # -------------------------------------------------------------------------
    def generate(self, prompt: str) -> str:
        contents = self._build_contents(user_text=prompt)
        return self._request({"contents": contents})
    

    # -------------------------------------------------------------------------
    # 2. MULTIMODAL INFERENCE (Images)
    # -------------------------------------------------------------------------
    """
    
    """
    def multimodal(self, prompt: str, image_paths: List[str]):
        base64_images = [load_image_base64(path) for path in image_paths]
        contents = self._build_contents(user_text=prompt, images=base64_images)
        return self._request({"contents": contents})

    # -------------------------------------------------------------------------
    # 3. STRUCTURED OUTPUT (JSON schema)
    # -------------------------------------------------------------------------
    def structured_json(self, prompt: str, schema: dict):
        payload = {
            "contents": self._build_contents(user_text=prompt),
            "generationConfig": {
                "responseMimeType": "application/json",
                "responseSchema": schema
            }
        }
        return json.loads(self._request(payload))

    # -------------------------------------------------------------------------
    # 4. STRUCTURED Pydantic Output
    # -------------------------------------------------------------------------
    def structured(self, prompt: str, model: Type[BaseModel]):
        schema = model.model_json_schema()
        payload = {
            "contents": self._build_contents(user_text=prompt),
            "generationConfig": {
                "responseMimeType": "application/json",
                "responseSchema": schema
            }
        }
        result_text = self._request(payload)
        return model.model_validate_json(result_text)

    # -------------------------------------------------------------------------
    # 5. FUNCTION CALLING (Tools)
    # -------------------------------------------------------------------------
    def generate_with_tools(self, prompt: str):
        contents = self._build_contents(user_text=prompt)

        # convert Pydantic tools into Gemini format
        tool_payload = []
        if self.tools:
            tool_payload.append({
                "functionDeclarations": [tool.model_dump() for tool in self.tools]
            })

        payload = {"contents": contents}
        if tool_payload:
            payload["tools"] = tool_payload

        return self._raw_request(payload)
    
    @staticmethod
    def extract_tool_call(response_json):
        parts = response_json["candidates"][0]["content"]["parts"]
        for p in parts:
            if "functionCall" in p:
                return p["functionCall"]
        return None

    # -------------------------------------------------------------------------
    # 6. CHAT SESSIONS WITH MEMORY
    # -------------------------------------------------------------------------
    def send(self, user_message: str):
        # store user message
        self.history.append({
            "role": "user", 
            "text": user_message
        })

        # Build messages including memory
        # Gemini does NOT allow system role → convert system/context into first user turn
        parts = []

        # parts prompt injected as text, not a system role
        if self.system_prompt:
            parts.append({"text": f"[SYSTEM PROMPT]\n{self.system_prompt}"})

        # persistent context blocks
        for ctx in self.context_blocks:
            parts.append({"text": f"[CONTEXT]\n{ctx}"})

        # conversation history
        for turn in self.history[:-1]:  
            parts.append({"text": f"{turn['role'].upper()}: {turn['text']}"} )

        # latest user message
        parts.append({"text": user_message})

        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": parts
                }
            ]
        }
        reply_text = self._request(payload)

        # store assistant reply
        self.history.append({"role": "assistant", "text": reply_text})

        return reply_text


"""
### Basic Prompting Example
```
    gem = Gemini(
        api_key="xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx",
        model="gemini-2.0-flash")

    result = gem.generate("Explain overfitting in one paragraph.")
    print(result)
```
    > Overfitting happens when a machine learning model learns.... 
```
"""
