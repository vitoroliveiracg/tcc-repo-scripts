import time

import httpx
from ollama import Client

from estegano.comum.chave import posicoes_da_senha
from estegano.comum.texto import limpar, posicao
from estegano.comum.tipos_textuais import TIPOS_TEXTUAIS
from estegano.p1_pedido_direto import estrategia as p1
from estegano.p2_lista_numerada import estrategia as p2
from estegano.p3_controle_codigo import estrategia as p3

ESTRATEGIAS = {"P1": p1.DESCRICAO, "P2": p2.DESCRICAO, "P3": p3.DESCRICAO}
GERADORES = {"P1": p1.gerar_paragrafo, "P2": p2.gerar_paragrafo, "P3": p3.gerar_paragrafo}


class EsteganografiaComSenha:
    def __init__(self, modelo, estrategia, max_tentativas=5, timeout_seconds=60, think=None):
        self.modelo = modelo
        self.estrategia = estrategia
        self.max_tentativas = max_tentativas
        self.timeout_seconds = timeout_seconds
        self.think = think
        self.client = Client(timeout=timeout_seconds)
        self.estatisticas = []

    def _gerar(self, prompt):
        kwargs = {"think": self.think} if self.think is not None else {}
        try:
            r = self.client.chat(model=self.modelo, messages=[{"role": "user", "content": prompt}],
                                 options={"temperature": 0.9, "num_ctx": 2048}, **kwargs)
            return r.message.content or "", False
        except httpx.TimeoutException:
            return "", True

    def _contexto(self, tema, tipo, genero, anterior, i, n):
        descricao = TIPOS_TEXTUAIS[tipo]["generos"][genero]
        texto = (f"Tema: {tema}. Tipo textual: {tipo}. Gênero: {genero} ({descricao}). "
                 f"Este é o parágrafo {i} de {n}.")
        if anterior:
            texto += f"\nParágrafo anterior, para dar continuidade: \"{anterior}\""
        return texto

    # ====
    # Codificação
    # ====
    def codificar(self, mensagem, senha, tema, tipo, genero):
        palavras = mensagem.split()
        posicoes = posicoes_da_senha(senha, len(palavras))
        gerador = GERADORES[self.estrategia]
        paragrafos = []
        self.estatisticas = []
        for i, (palavra, k) in enumerate(zip(palavras, posicoes), 1):
            contexto = self._contexto(tema, tipo, genero, paragrafos[-1] if paragrafos else "", i, len(palavras))
            inicio = time.time()
            melhor, feedback, timeouts, posicoes_obtidas = "", "", 0, []
            sucesso = False
            for tentativa in range(1, self.max_tentativas + 1):
                paragrafo, timeout = gerador(self._gerar, palavra, k, contexto, feedback)
                timeouts += int(timeout)
                p = posicao(paragrafo, palavra) if paragrafo else -1
                posicoes_obtidas.append(p)
                if paragrafo and (not melhor or abs(p - k) < abs(posicao(melhor, palavra) - k)):
                    melhor = paragrafo
                if p == k:
                    sucesso = True
                    break
                feedback = (f"\nATENÇÃO: na tentativa anterior a palavra '{palavra}' ficou na posição {p}"
                            if p > 0 else f"\nATENÇÃO: na tentativa anterior a palavra '{palavra}' não apareceu")
                feedback += f", mas precisa estar na posição {k}."
            paragrafos.append(melhor or f"[falha ao gerar o parágrafo {i}]")
            self.estatisticas.append({
                "palavra": palavra, "paragrafo": i, "posicao_alvo": k,
                "posicao_obtida": posicao(melhor, palavra) if melhor else -1,
                "posicoes_por_tentativa": posicoes_obtidas, "sucesso": sucesso,
                "tentativas": tentativa, "timeouts": timeouts,
                "tempo_s": round(time.time() - inicio, 2),
                "palavras_paragrafo": len(melhor.split()),
                "ocorrencias": sum(1 for w in melhor.split() if limpar(w) == palavra.lower()),
            })
        return "\n\n".join(paragrafos)
