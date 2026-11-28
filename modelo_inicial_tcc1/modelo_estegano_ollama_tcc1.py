"""
Script de teste do modelo inicial (TCC 1), preservado como estava no commit 18d4c04. Rode desta pasta:
python modelo_estegano_ollama_tcc1.py
"""
from ollama_chat_tcc1 import OllamaChat
import re

modelos = ["gemma3:4b", "deepseek-r1:7b"]
mensagem = "Meu nome Vitor"
palavra_chave = "importante" # [4, 6, 6]
tema = "Reciclagem"

for modelo in modelos:

    with OllamaChat(modelo) as olChat:
        texto_final = olChat.enconde_message(mensagem, palavra_chave, tema)

    nome_arquivo = re.sub(r'_{2,}', '_', re.sub(r'[\/:*?"<>|]', '_', f"saida_teste_{modelo}.txt") ).strip('_')
    with open(f"saidas_txt/{nome_arquivo}", "w", encoding="utf-8") as t:
        t.write(texto_final)
