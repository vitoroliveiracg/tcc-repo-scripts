import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raiz do repositório (pacote estegano)
from estegano.p0_token.ollama_chat import OllamaChat
from ollama import Client
import json

# Script de execução da esteganografia
modelo = "llama3" # Modelo escolhido
mensagem = "Meu nome Vitor"
tema = "Reciclagem"
tipo = "Narrativo" # Chave de TIPOS_TEXTUAIS em estegano/comum/tipos_textuais.py
genero = "Conto" # Gênero pertencente ao tipo escolhido

client = Client()

print(f"\n{'='*50}\nIniciando esteganografia com o modelo: {modelo}\n{'='*50}")

try:
    # 1. CODIFICAÇÃO
    print(f"[{modelo}] Iniciando codificação...")
    with OllamaChat(modelo, max_retries=30) as olChat:
        texto_final, token = olChat.encode_message(mensagem, tema, tipo, genero)

    print("\nTexto gerado com sucesso!")
    print(f"Token gerado: {token}")

    # Garante que a pasta existe
    os.makedirs("saidas_txt", exist_ok=True)

    # Salva o texto e o token em um arquivo JSON
    arquivo_saida = f"saidas_txt/saida_{modelo}.json"
    dados_saida = {
        "modelo": modelo,
        "mensagem_original": mensagem,
        "tema": tema,
        "tipo_textual": tipo,
        "genero_textual": genero,
        "texto_gerado": texto_final,
        "token": token
    }
    
    with open(arquivo_saida, "w", encoding="utf-8") as f:
        json.dump(dados_saida, f, indent=4, ensure_ascii=False)
        
    print(f"Resultado salvo em: {arquivo_saida}")

    # 2. DECODIFICAÇÃO (Validação)
    print(f"\n[{modelo}] Iniciando validação da decodificação...")
    
    # Lê do arquivo recém-criado para simular o fluxo real e atestar que funciona
    with open(arquivo_saida, "r", encoding="utf-8") as f:
        dados_lidos = json.load(f)
        
    texto_para_decodificar = dados_lidos["texto_gerado"]
    token_para_decodificar = dados_lidos["token"]
    
    with OllamaChat(modelo) as olChat:
        mensagem_decodificada = olChat.decode_message(texto_para_decodificar, token_para_decodificar)

    print(f"\n--- Resultado da Decodificação ---")
    print(f"Mensagem Original: {mensagem}")
    print(f"Mensagem Decodificada: {mensagem_decodificada}")

except Exception as e:
    print(f"\nErro durante o processo: {e}")
