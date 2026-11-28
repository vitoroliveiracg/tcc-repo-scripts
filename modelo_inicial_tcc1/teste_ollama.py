"""Primeiro teste de conexão com o Ollama (início do TCC 2)."""
# pip install ollama

from ollama import chat
from ollama import ChatResponse

response: ChatResponse = chat(model='qwen3.5:9b', messages=[
  {
    'role': 'user',
    'content': 'Olá!',
  },
])
# print(response['message']['content'])
# or access fields directly from the response object
# print(response.message.content)
print(response)