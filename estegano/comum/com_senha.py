import time
from concurrent.futures import ThreadPoolExecutor

import httpx
from ollama import Client

from estegano.comum.chave import POSICAO_MAXIMA, posicoes_da_senha
from estegano.comum.texto import limpar, posicao
from estegano.comum.tipos_textuais import TIPOS_TEXTUAIS
from estegano.p1_pedido_direto import estrategia as p1
from estegano.p2_lista_numerada import estrategia as p2
from estegano.p3_controle_codigo import estrategia as p3
from estegano.p3_controle_codigo import estrategia_v2 as p3v2
from estegano.p4_frase_ancora import estrategia as p4

ESTRATEGIAS = {"P1": p1.DESCRICAO, "P2": p2.DESCRICAO, "P3": p3.DESCRICAO, "P3v2": p3v2.DESCRICAO,
               "P4": p4.DESCRICAO}
GERADORES = {"P1": p1.gerar_paragrafo, "P2": p2.gerar_paragrafo, "P3": p3.gerar_paragrafo,
             "P3v2": p3v2.gerar_paragrafo, "P4": p4.gerar_paragrafo}
# O P1, o P2 e o P3 usam a faixa padrão de posições (3 a 20)
POSICAO_MAXIMA_POR_ESTRATEGIA = {"P4": p4.POSICAO_MAXIMA}

# Pedidos simultâneos do P4. Usar 2 só compensa com o modelo inteiro na GPU.
PEDIDOS_SIMULTANEOS = 1

# No P4, a palavra pode aparecer antes de k; senão, palavras comuns ("a", "de") falham. O P1, o P2 e o P3 exigem a
# primeira ocorrência, a regra do benchmark.
ACEITA_PALAVRA_REPETIDA = {"P4"}


def posicao_maxima(estrategia):
    """A posição máxima usada pela estratégia. A decodificação precisa usar a mesma."""
    return POSICAO_MAXIMA_POR_ESTRATEGIA.get(estrategia, POSICAO_MAXIMA)


class _Gerador:
    """O que as estratégias recebem para chamar a LLM: `gerar(prompt, prefill=None)` e, para o P4,
    `gerar.varios(prompts)` e `gerar.paralelo`."""

    def __init__(self, est):
        self._est = est
        self.paralelo = est.paralelo

    def __call__(self, prompt, prefill=None):
        return self._est._gerar(prompt, prefill)

    def varios(self, prompts):
        """Até `paralelo` pedidos de cada vez; respostas na mesma ordem."""
        if self.paralelo == 1 or len(prompts) == 1:
            return [self._est._gerar(p) for p in prompts]
        with ThreadPoolExecutor(max_workers=self.paralelo) as executor:
            return list(executor.map(self._est._gerar, prompts))


class EsteganografiaComSenha:
    def __init__(self, modelo, estrategia, max_tentativas=5, timeout_seconds=60, think=None,
                 paralelo=PEDIDOS_SIMULTANEOS, host=None):
        """`host`: o endereço do Ollama. None usa o Ollama deste computador; veja endereco_llm em servidores.py."""
        self.modelo = modelo
        self.estrategia = estrategia
        self.max_tentativas = max_tentativas
        self.timeout_seconds = timeout_seconds
        self.think = think
        self.paralelo = max(1, int(paralelo))
        self.host = host
        self.client = Client(host=host, timeout=timeout_seconds)
        self.estatisticas = []

    def _gerar(self, prompt, prefill=None):
        """Chama a LLM. Com `prefill`, o texto vai como começo da resposta, e a LLM só o continua."""
        kwargs = {"think": self.think} if self.think is not None else {}
        mensagens = [{"role": "user", "content": prompt}]
        if prefill:
            mensagens.append({"role": "assistant", "content": prefill})
        try:
            r = self.client.chat(model=self.modelo, messages=mensagens,
                                 options={"temperature": 0.9, "num_ctx": 2048}, **kwargs)
            return r.message.content or "", False
        except httpx.TimeoutException:
            return "", True

    def _posicao(self, paragrafo, palavra, k):
        """k, se a palavra está em k e a estratégia aceita repetição; senão, a primeira ocorrência."""
        ws = paragrafo.split()
        if self.estrategia in ACEITA_PALAVRA_REPETIDA and 1 <= k <= len(ws) and limpar(ws[k - 1]) == palavra.lower():
            return k
        return posicao(paragrafo, palavra)

    def _contexto(self, tema, tipo, genero, anterior, i, n):
        descricao = TIPOS_TEXTUAIS[tipo]["generos"][genero]
        texto = (f"Tema: {tema}. Tipo textual: {tipo}. Gênero: {genero} ({descricao}). "
                 f"Este é o parágrafo {i} de {n}.")
        if anterior:
            texto += f"\nParágrafo anterior, para dar continuidade: \"{anterior}\""
        return texto

    def codificar(self, mensagem, senha, tema, tipo, genero, progresso=None):
        """`progresso(i, n)` é chamado depois de cada parágrafo."""
        palavras = mensagem.split()
        posicoes = posicoes_da_senha(senha, len(palavras), posicao_maxima(self.estrategia))
        gerador = GERADORES[self.estrategia]
        gerar = _Gerador(self)
        paragrafos = []
        self.estatisticas = []
        for i, (palavra, k) in enumerate(zip(palavras, posicoes), 1):
            contexto = self._contexto(tema, tipo, genero, paragrafos[-1] if paragrafos else "", i, len(palavras))
            inicio = time.time()
            melhor, feedback, timeouts, posicoes_obtidas = "", "", 0, []
            sucesso = False
            for tentativa in range(1, self.max_tentativas + 1):
                paragrafo, timeout = gerador(gerar, palavra, k, contexto, feedback)
                timeouts += int(timeout)
                p = self._posicao(paragrafo, palavra, k) if paragrafo else -1
                posicoes_obtidas.append(p)
                if paragrafo and (not melhor or abs(p - k) < abs(self._posicao(melhor, palavra, k) - k)):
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
                "posicao_obtida": self._posicao(melhor, palavra, k) if melhor else -1,
                "posicoes_por_tentativa": posicoes_obtidas, "sucesso": sucesso,
                "tentativas": tentativa, "timeouts": timeouts,
                "tempo_s": round(time.time() - inicio, 2),
                "palavras_paragrafo": len(melhor.split()),
                "ocorrencias": sum(1 for w in melhor.split() if limpar(w) == palavra.lower()),
            })
            if progresso:
                progresso(i, len(palavras))
        return "\n\n".join(paragrafos)
