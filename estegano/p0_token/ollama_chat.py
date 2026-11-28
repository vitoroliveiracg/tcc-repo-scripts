from ollama import Client
from typing import List, Dict, Union
import json
import re
import time
import httpx
from cryptography.fernet import Fernet

# Tipos textuais disponíveis e seus gêneros (catálogo comum a todos os modelos)
from estegano.comum.tipos_textuais import TIPOS_TEXTUAIS

class OllamaChat:

    model_client: Client = None
    model = None

    # Chave fixa para gerar token de mesmo tamanho
    _ENCRYPTION_KEY = b'kK1mN1_T3L7s-JgC_kYJ0hZf5M9G5Rz1R8uF1wL2Gv4='
    _FIXED_PAD_LENGTH = 512

    def __init__(self, model = 'gemma3:4b', max_retries=3, timeout_seconds=60, think=None, verbose=True):
        self.model = model
        self.max_retries = max_retries
        self.timeout_seconds = timeout_seconds
        self.think = think # None usa o padrão do modelo; True/False liga ou desliga o raciocínio
        self.verbose = verbose # Exibe o texto gerado em tempo real
        self.ultimo_timeout = False
        self.estatisticas: List[Dict] = [] # Métricas por palavra da última codificação
        self.clear_chat_history()


    def clear_chat_history(self):
        self.chat_history: List[Dict[str, str]] = [
            {
                'role': 'system',
                'content': 'Você é um esteganógrafo linguístico. Sua tarefa é criar parágrafos introduzindo de forma natural uma PALAVRA SECRETA em cada um, mantendo a coerência textual. Responda apenas com o parágrafo solicitado.'
            }
        ]

    def send_user_message(self, prompt: str) -> str:
        self.chat_history.append({
            'role': 'user',
            'content': prompt
        })

        print("Mandando pra IA")
        assistant_response_content = ""
        options = {
            'temperature': 0.9, 
            'num_ctx': 2048 # Força o modelo a reservar apenas 2048 tokens de VRAM.
        }
        
        chat_kwargs = {}
        if self.think is not None:
            chat_kwargs['think'] = self.think

        self.ultimo_timeout = False
        start_time = time.time()
        try:
            for part in self.model_client.chat(
                model=self.model, messages=self.chat_history, stream=True, options=options, **chat_kwargs
            ):
                # Só é checado quando chega um chunk; o timeout HTTP do Client cobre o caso de o stream parar
                if time.time() - start_time > self.timeout_seconds:
                    print(f"\nTempo limite de {self.timeout_seconds}s excedido. Interrompendo geração.")
                    self.ultimo_timeout = True
                    break

                chunk = part['message']['content'] or ''
                if self.verbose:
                    print(chunk, end='', flush=True)
                assistant_response_content += chunk
        except httpx.TimeoutException:
            print(f"\nSem resposta do Ollama por {self.timeout_seconds}s. Interrompendo geração.")
            self.ultimo_timeout = True
        print()

        # Alguns modelos destacam a palavra secreta em negrito (**palavra**), o que denuncia a mensagem
        assistant_response_content = re.sub(r'\*+|_{2,}', '', assistant_response_content)
        # Cada resposta é um único parágrafo: quebras de linha internas (inclusive linhas em branco)
        # desalinhariam a separação por \n\n na decodificação
        assistant_response_content = ' '.join(assistant_response_content.split())

        self.chat_history.append({
            'role': 'assistant',
            'content': assistant_response_content,
        })

        return assistant_response_content
    
    def _encrypt_sequence(self, sequence: List[int]) -> str:
        f = Fernet(self._ENCRYPTION_KEY)
        data = json.dumps(sequence)
        # Pad com espaços para garantir um tamanho fixo do payload antes de criptografar
        if len(data) < self._FIXED_PAD_LENGTH:
            data = data.ljust(self._FIXED_PAD_LENGTH, ' ')
        return f.encrypt(data.encode('utf-8')).decode('utf-8')

    def _decrypt_sequence(self, token: str) -> List[int]:
        f = Fernet(self._ENCRYPTION_KEY)
        data = f.decrypt(token.encode('utf-8')).decode('utf-8')
        data = data.strip() # Remove o padding
        return json.loads(data)

    def encode_message(self, message: str, topic: str, tipo: str = None, genero: str = None) -> tuple[str, str]:
        words = message.split()

        if not words:
            return "", ""

        if tipo is not None and tipo not in TIPOS_TEXTUAIS:
            raise ValueError(f"Tipo textual inválido: '{tipo}'.")
        if genero is not None and (tipo is None or genero not in TIPOS_TEXTUAIS[tipo]["generos"]):
            raise ValueError(f"Gênero '{genero}' não pertence ao tipo textual '{tipo}'.")

        sequence_size = len(words)
        sequence = []
        final_encoded_text = []
        self.estatisticas = []

        for i, word in enumerate(words):
            prompt_data = {
                "task": "Esconder uma palavra específica de forma natural dentro de um parágrafo.",
                "parameters": {
                    "secret_word": word,
                    "theme": topic,
                    "context": f"Este é o parágrafo {i + 1} de um total de {sequence_size}."
                },
                "rules": [
                    "A palavra secreta deve aparecer exatamente UMA vez no texto.",
                    "Não diferencie maiúsculas e minúsculas para a palavra a ser escondida.",
                    "O texto final deve ser em português brasileiro fluído e natural."
                ],
                "constraints": [
                    "Gere apenas UM único parágrafo de texto corrido.",
                    "A palavra pode estar em qualquer posição do texto, desde que faça sentido.",
                    "Proibido incluir explicações, introduções ou notas de rodapé.",
                    "A saída deve conter estritamente o parágrafo resultante."
                ],
                "example_structure": f"A sustentabilidade é importante e devemos praticar a {word} todos os dias."
            }
            if tipo:
                prompt_data["parameters"]["text_type"] = f"{tipo}: {TIPOS_TEXTUAIS[tipo]['descricao']}"
                regra_estilo = f"O parágrafo deve seguir as características do tipo {tipo.lower()}"
                if genero:
                    prompt_data["parameters"]["genre"] = f"{genero}: {TIPOS_TEXTUAIS[tipo]['generos'][genero]}"
                    regra_estilo += f" e do gênero {genero}"
                prompt_data["rules"].append(regra_estilo + ", dando continuidade ao texto dos parágrafos anteriores.")
            initial_prompt = json.dumps(prompt_data, indent=4, ensure_ascii=False)
            
            history_before_this_word = list(self.chat_history)
            success = False
            last_response = ""
            
            inicio_palavra = time.time()
            tentativas = 1

            # Primeira tentativa
            print(f"Enviando mensagem pro assistente (Tentativa 1/{self.max_retries}).")
            current_response = self.send_user_message(initial_prompt)
            timeouts = int(self.ultimo_timeout)

            for attempt in range(self.max_retries):
                last_response = current_response
                response_words = current_response.split()
                
                # Busca a posição da palavra
                found_index = -1
                for idx, res_word in enumerate(response_words):
                    cleaned_res_word = re.sub(r'[^\w]', '', res_word).lower()
                    if cleaned_res_word == word.lower():
                        found_index = idx + 1 # 1-indexed
                        break

                if found_index != -1:
                    print(f"\nSucesso! Palavra '{word}' encontrada na posição {found_index}.")
                    sequence.append(found_index)
                    success = True
                    break

                # Se chegou aqui, falhou. Prepara para a próxima tentativa, se houver.
                if attempt < self.max_retries - 1:
                    print(f"\nFalha na tentativa {attempt + 1}. A palavra '{word}' não foi encontrada na resposta. Retentando...")
                    
                    retry_prompt_data = {
                        "task": "Corrigir a resposta anterior.",
                        "feedback": f"A palavra secreta '{word}' não foi encontrada no parágrafo gerado.",
                        "instruction": "Por favor, reformule o parágrafo garantindo que a palavra secreta seja incluída de forma natural. Responda apenas com o parágrafo corrigido."
                    }
                    retry_prompt = json.dumps(retry_prompt_data, indent=4, ensure_ascii=False)
                    
                    print(f"Enviando pedido de correção (Tentativa {attempt + 2}/{self.max_retries}).")
                    current_response = self.send_user_message(retry_prompt)
                    tentativas += 1
                    timeouts += int(self.ultimo_timeout)
                else:
                    print(f"\nFalha na tentativa final {attempt + 1}.")
                    # Mesmo falhando, insere um índice 1 falso para não quebrar o tamanho da sequência
                    sequence.append(1)

            # Limpa o histórico de tentativas desta palavra e adiciona apenas o resultado final
            self.chat_history = history_before_this_word
            self.chat_history.append({'role': 'user', 'content': initial_prompt})
            self.chat_history.append({'role': 'assistant', 'content': last_response})
            
            if not success:
                print(f"Falha ao inserir a palavra '{word}' após {self.max_retries} tentativas. Usando a última resposta.")

            final_encoded_text.append(last_response)
            self.estatisticas.append({
                "palavra": word,
                "paragrafo": i + 1,
                "tentativas": tentativas,
                "sucesso": success,
                "timeouts": timeouts,
                "tempo_s": round(time.time() - inicio_palavra, 2),
                "ocorrencias": sum(1 for w in last_response.split() if re.sub(r'[^\w]', '', w).lower() == word.lower()),
                "palavras_paragrafo": len(last_response.split())
            })

        self.clear_chat_history()
        
        # Gera o token criptografado contendo as posições
        token = self._encrypt_sequence(sequence)

        return "\n\n".join(final_encoded_text), token
    
    def decode_message(self, encoded_text: str, token: str) -> str:
        
        paragraphs = [p.strip() for p in encoded_text.split('\n\n') if p.strip()]
        
        if not paragraphs:
            return ""
            
        try:
            sequence = self._decrypt_sequence(token)
        except Exception as e:
            print(f"Erro ao descriptografar o token: {e}")
            return "[ERRO: Token inválido]"
        
        decoded_words = []
        for paragraph, position in zip(paragraphs, sequence):
            words = paragraph.split()
            if position <= len(words) and position > 0:
                # Limpa a palavra de pontuações
                word = words[position - 1]
                cleaned_word = re.sub(r'[^\w]', '', word)
                decoded_words.append(cleaned_word)
            else:
                decoded_words.append("[ERRO: Posição inválida]")
                
        return " ".join(decoded_words)


    def __enter__(self):
        # O timeout HTTP limita a espera entre chunks, evitando que um stream parado trave a execução
        self.model_client = Client(timeout=self.timeout_seconds)

        # Download e carregamento podem demorar mais que o timeout, então usam um cliente sem limite
        client_sem_timeout = Client()
        try:
            client_sem_timeout.show(self.model)
        except Exception:
            print(f"Baixando modelo {self.model}...")
            client_sem_timeout.pull(self.model)
            print(f"Modelo {self.model} baixado com sucesso!")

        # Carrega o modelo na memória antes da primeira geração (prompt vazio só carrega)
        client_sem_timeout.generate(model=self.model, prompt='')

        return self

    def __exit__(self, exception_type, exception_value, exception_traceback):
        pass
