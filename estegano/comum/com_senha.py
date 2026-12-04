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
# Posição máxima da palavra no parágrafo. As estratégias do benchmark usam a faixa padrão (3 a 20).
POSICAO_MAXIMA_POR_ESTRATEGIA = {"P4": p4.POSICAO_MAXIMA}


# Quantos pedidos independentes (as opções de frase do P4) vão ao Ollama ao mesmo tempo. O Ollama só os processa
# juntos se OLLAMA_NUM_PARALLEL permitir; senão, ele os põe numa fila e responde um de cada vez, e o resultado é o
# mesmo, só sem o ganho de tempo. O P1, o P2 e o P3 não fazem pedidos simultâneos.
# O padrão é 1: na medição de 2026-12-03, 2 pedidos ganharam 10% com o gemma3:4b (inteiro na GPU) e perderam 24%
# com o gemma2:9b (parte na CPU). Use 2 só quando o modelo couber inteiro na placa de vídeo.
PEDIDOS_SIMULTANEOS = 1


def posicao_maxima(estrategia):
    """A posição máxima usada pela estratégia. A decodificação precisa usar a mesma."""
    return POSICAO_MAXIMA_POR_ESTRATEGIA.get(estrategia, POSICAO_MAXIMA)


class _Gerador:
    """O que as estratégias recebem para chamar a LLM: `gerar(prompt, prefill=None)`, como sempre, e também
    `gerar.varios(prompts)` (vários pedidos ao mesmo tempo, usado pelo P4) e `gerar.paralelo`."""

    def __init__(self, est):
        self._est = est
        self.paralelo = est.paralelo

    def __call__(self, prompt, prefill=None):
        return self._est._gerar(prompt, prefill)

    def varios(self, prompts):
        """Faz os pedidos ao mesmo tempo (até `paralelo` de cada vez) e devolve as respostas na mesma ordem."""
        if self.paralelo == 1 or len(prompts) == 1:
            return [self._est._gerar(p) for p in prompts]
        with ThreadPoolExecutor(max_workers=self.paralelo) as executor:
            return list(executor.map(self._est._gerar, prompts))


class EsteganografiaComSenha:
    def __init__(self, modelo, estrategia, max_tentativas=5, timeout_seconds=60, think=None,
                 paralelo=PEDIDOS_SIMULTANEOS):
        self.modelo = modelo
        self.estrategia = estrategia
        self.max_tentativas = max_tentativas
        self.timeout_seconds = timeout_seconds
        self.think = think
        self.paralelo = max(1, int(paralelo))
        self.client = Client(timeout=timeout_seconds)  # O cliente do ollama (httpx) pode ser usado por várias threads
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
    def codificar(self, mensagem, senha, tema, tipo, genero, progresso=None):
        """`progresso(i, n)`, se informado, é chamado depois de cada parágrafo (usado pela interface web)."""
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
            if progresso:
                progresso(i, len(palavras))
        return "\n\n".join(paragrafos)
