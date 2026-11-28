"""
Modelo inicial (TCC 1), preservado como estava no commit 18d4c04 (2025-10-17). Não é usado nos experimentos.

Proposta original: uma palavra-chave (senha) gera, via SHA-256, a sequência de posições (1 a 25) e o LLM é
instruído a pôr cada palavra da mensagem na posição pedida. Os experimentos do TCC 2 mostraram que os LLMs não
conseguem posicionar palavras por contagem (estratégia P1, 0,1% de recuperação), o que levou ao P0 (token) e ao
P3 (posição controlada pelo código), em repo_scripts/estegano/.
"""
from ollama import Client
from typing import List, Dict, Union
import random
import hashlib

class OllamaChat:

    model_client: Client = None
    model = None

    _SEQUENCE_RANGE_LIMIT_MIN = 1
    _SEQUENCE_RANGE_LIMIT_MAX = 25

    def __init__(self, model = 'gemma3:4b'):
        
        self.model = model
        self.clear_chat_history()


    def clear_chat_history(self):
        
        self.chat_history: List[Dict[str, str]] = [
            {
                'role': 'system',
                'content': 'Você é um esteganógrafo linguístico. Sua única tarefa é criar um ÚNICO parágrafo para esconder uma PALAVRA SECRETA por vez.'
            }
        ]

    def send_user_message(self, prompt: str) -> str:
        
        self.chat_history.append({
            'role': 'user',
            'content': prompt
        })

        response = self.model_client.chat(
            model=self.model,
            messages=self.chat_history,
        )

        assistant_response = response['message']['content']

        self.chat_history.append({
            'role': 'assistant',
            'content': assistant_response
        })

        return assistant_response
    
    def generate_sequence(self, key_text: str, size: int) -> List[int]:

        hash_object = hashlib.sha256(key_text.encode('utf-8')) # SHA-256 a partir do texto
        
        seed_value = int(hash_object.hexdigest()[0:16], 16)  # 8 primeiros bytes do SHA-256
    
        random.seed(seed_value)
    
        sequence = []
        
        for _ in range(size):
            num = random.randint(self._SEQUENCE_RANGE_LIMIT_MIN, self._SEQUENCE_RANGE_LIMIT_MAX)
            sequence.append(num)
            
        random.seed(None) 
        
        return sequence
    
    def enconde_message(self, message: str, key_text: str, topic: str) -> str:

        words = message.split()
        
        if not words:
            return ""

        sequence_size = len(words)
        sequence = self.generate_sequence(key_text, sequence_size)
        print(sequence)
        
        if len(sequence) != sequence_size:
            raise ValueError("Tamanho da sequência difere da quantidade de palavras.")
            
        final_encoded_text = []
        
        for i, (word, number) in enumerate(zip(words, sequence)):
            if i == 1:
                prompt = f"""
Você receberá a PALAVRA SECRETA e a POSIÇÃO para esconder.

Regras de Saída:
1. Gere um ÚNICO parágrafo de texto corrido.
2. A palavra SECRETA ('{word}') deve ser a palavra número {number} do parágrafo.
3. Considere TUDO como uma palavra para contagem (incluindo artigos, preposições e pontuações separadas por espaço, se for o caso). A contagem começa em 1.
4. O parágrafo não deve conter nenhuma explicação ou texto adicional. Responda APENAS com o parágrafo.
5. Tema do parágrafo será: '{topic}'.

Contexto: esse será o primeiro de {sequence_size} parágrafos.

A palavra a esconder é: {word}
A posição desejada é: {number}
                """
            else:
                prompt = f"""
Você receberá a PALAVRA SECRETA e a POSIÇÃO para esconder.

Regras de Saída:
1. Gere um ÚNICO parágrafo de texto corrido, continuando o contexto dos parágrafos anteriores.
2. A palavra SECRETA ('{word}') deve ser a palavra número {number} do parágrafo.
3. Considere TUDO como uma palavra para contagem (incluindo artigos, preposições e pontuações separadas por espaço, se for o caso). A contagem começa em 1.
4. O parágrafo não deve conter nenhuma explicação ou texto adicional. Responda APENAS com o parágrafo.
5. Tema do parágrafo é: '{topic}', e deverá continuar assim.

Contexto: esse será o parágrafo {i} de {sequence_size} parágrafos.

A palavra a esconder é: {word}
A posição desejada é: {number}
                """
            
            assistant_response = self.send_user_message(prompt)
            
            final_encoded_text.append(assistant_response)
        
        self.clear_chat_history()

        return "\n\n".join(final_encoded_text)
    
    def decode_message(self, message: str) -> str:
        # fazer
        pass


    def __enter__(self):
        
        self.model_client = Client()
        return self

    def __exit__(self, exception_type, exception_value, exception_traceback):
        
        pass
