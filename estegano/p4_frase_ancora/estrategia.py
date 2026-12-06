"""
P4 (frase-âncora): a LLM escreve opções de frase com a palavra, e o código escolhe a que põe a palavra na posição k
da senha. As decisões estão em docs/decisoes.md.
"""
import random
import re

from estegano.comum.texto import FIM_DE_FRASE, limpar, normalizar_paragrafo, primeiro_paragrafo, repete_inicio, tem_texto
from estegano.p3_controle_codigo import estrategia_v2 as v2

DESCRICAO = "Frase-âncora: a LLM escreve a frase com a palavra e o código escolhe a que encaixa"

TENTATIVAS_INICIO = 4     # começos antes do P3 v2
ANCORAS_POR_INICIO = 2    # pontos do começo tentados
PEDIDOS_DE_OPCOES = 2     # por fim de frase
OPCOES_POR_PEDIDO = 8
FILTROS_POR_PEDIDO = 3    # opções filtradas por pedido
TENTATIVAS_CONTINUACAO = 3
J_CONFORTAVEL = 6         # posição preferida da palavra na frase
POSICOES_POR_PEDIDO = 3   # posições sugeridas por pedido

POSICAO_MAXIMA = 80       # com 3 a 20, a palavra ficava no começo
FRASES_DEPOIS = (1, 4)    # frases depois da frase-âncora (sorteado)
ACEITAR_PALAVRA_NO_FIM = 0.3  # a LLM tende a pôr a palavra no fim

# Comentários da LLM sobre a tarefa ("[Acrescentando...]", "(Note: ...)") e rótulos ("Continuação")
_COMENTARIO = re.compile(
    r"\[|\]|```|\bplaintext\b|\((?:note|nota|obs)|\b(?:acrescentando|conforme (?:o )?solicitado|como solicitado|"
    r"como pedido|frases? finais|aqui (?:está|estão)|segue[m]? (?:a|as) (?:frase|opç))", re.I)
_ROTULO = re.compile(r"(?:^|[.!?]\s+)(?:Continuação|Opção|Resposta|Parágrafo|Texto)\b(?!\s+(?:d[oa]s?|que|foi|era|é)\b)"
                     r"|\b(?:Continuação|Resposta):")
_INGLES = {"the", "and", "of", "to", "is", "are", "with", "while", "word", "words", "sentence", "sentences", "above",
           "requested", "exactly", "once", "this", "that", "here", "note", "position"}

# Classes de palavras usadas em _par_ruim
_DETERMINANTES = {"o", "a", "os", "as", "um", "uma", "uns", "umas", "do", "da", "dos", "das", "no", "na", "nos", "nas",
                  "ao", "aos", "à", "às", "pelo", "pela", "pelos", "pelas", "num", "numa", "dum", "duma"}
_CONTRACOES = _DETERMINANTES - {"o", "a", "os", "as", "um", "uma", "uns", "umas"}
_INDEFINIDOS = {"um", "uma", "uns", "umas"}
_DE = {"de", "do", "da", "dos", "das"}
_PREPOSICOES = {"de", "em", "com", "para", "por", "sem", "sob", "sobre", "até", "entre", "contra", "desde"}
_PRE_NOMINAIS = {"este", "esta", "estes", "estas", "esse", "essa", "esses", "essas", "aquele", "aquela", "aqueles",
                 "aquelas", "meu", "minha", "meus", "minhas", "teu", "tua", "seu", "sua", "seus", "suas", "nosso",
                 "nossa", "nossos", "nossas"}  # demonstrativos e possessivos

MODOS = []  # caminho de cada parágrafo ("opcoes" ou "v2")
_sorteio = random.Random()


def _ocorrencias(palavras, palavra):
    return [i for i, w in enumerate(palavras, 1) if limpar(w) == palavra.lower()]


def _fins_de_frase(palavras):
    """0 e as posições em que uma frase termina."""
    return [0] + [i for i, w in enumerate(palavras, 1) if FIM_DE_FRASE.search(w)]


def _tem_maiuscula(palavra):
    return palavra != palavra.lower()


def _fechar_frase(ws):
    """Maiúscula no início ("iPhone" fica igual) e ponto final."""
    ws = list(ws)
    if not _tem_maiuscula(ws[0][1:]):
        ws[0] = ws[0][:1].upper() + ws[0][1:]
    if not FIM_DE_FRASE.search(ws[-1]):
        ws[-1] = ws[-1].rstrip(",;:—–-") + "."
    return ws


def _tem_comentario(texto, palavra=None):
    """True se a LLM comentou a tarefa."""
    if _COMENTARIO.search(texto) or _ROTULO.search(texto):
        return True
    if palavra and re.search(r"[\"'“”‘’]" + re.escape(palavra) + r"[\"'“”‘’]", texto, re.I):
        return True
    return len({limpar(w) for w in texto.split()} & _INGLES) >= 2


def _emenda_ruim(ws, k):
    """True se a palavra k e uma vizinha formam um par impossível."""
    w = limpar(ws[k - 1])
    antes = limpar(ws[k - 2]) if k >= 2 and not FIM_DE_FRASE.search(ws[k - 2]) else ""
    depois = limpar(ws[k]) if k < len(ws) and not re.search(r"[,.;:!?)]$", ws[k - 1]) else ""
    return _par_ruim(antes, w) or _par_ruim(w, depois)


def _par_ruim(x, y):
    if not x or not y:
        return False
    if x in _INDEFINIDOS and y in _DE:
        return False  # "um dos": correto, mas cairia na regra seguinte
    if x in _PRE_NOMINAIS and y in _DETERMINANTES:
        return True  # "aquele no", "meu o"
    if x in _DETERMINANTES and (y in _DETERMINANTES or y in _PREPOSICOES and x in _CONTRACOES):
        return True  # "do no", "um a", "no de"
    if x in _PREPOSICOES - {"até", "entre", "desde"} and y in _CONTRACOES:
        return True  # "de no", "para do" ("até no Natal" é correto)
    if x in {"de", "em", "por", "com", "sem"} and y in {"de", "em", "por", "com", "sem", "para"}:
        return True  # "de em", "com de"
    return x in {"de", "em", "por"} and y in {"o", "a", "os", "as"}  # seriam "do", "no", "pelo"


def _copia(palavras, anterior, n=5):
    """True se o começo copia o parágrafo anterior."""
    inicio = [limpar(w) for w in palavras[:n]]
    return len(inicio) == n and any(anterior[i:i + n] == inicio for i in range(len(anterior) - n + 1))


def _pedir_inicio(gerar, palavra, k, contexto):
    """Começo cortado no último ponto final ([] se a LLM comentar a tarefa)."""
    # frases curtas dão mais pontos de partida
    frases = max(4, (k + 5) // 9 + 1)
    prompt = (f"{contexto}\n\nEscreva o começo deste parágrafo em português brasileiro, em texto corrido, com {frases} "
              f"ou {frases + 1} frases completas curtas e médias, de 5 a 12 palavras cada, e pelo menos {k + 5} "
              f"palavras no total. Comece de um jeito diferente do parágrafo anterior. Não use a palavra '{palavra}', "
              f"listas, títulos nem marcações. Responda apenas com o texto.")
    anterior = re.search(r'Parágrafo anterior, para dar continuidade: "(.*)"$', contexto, re.S)
    anterior = [limpar(w) for w in anterior.group(1).split()] if anterior else []
    timeout, palavras = False, []
    for _ in range(2):
        texto, t = gerar(prompt)
        timeout = timeout or t
        palavras = normalizar_paragrafo(primeiro_paragrafo(texto)).split()
        comentario = _tem_comentario(" ".join(palavras), palavra)
        if not _copia(palavras, anterior) and not comentario:
            break
    if comentario:
        return [], timeout
    for _ in range(3):  # começo curto: a LLM continua o próprio texto
        if len(palavras) >= k + 5 or not palavras:
            break
        extra, t = gerar(prompt, prefill=" ".join(palavras))
        timeout = timeout or t
        extra = normalizar_paragrafo(primeiro_paragrafo(extra)).split()
        if not extra or _tem_comentario(" ".join(extra), palavra):
            break
        palavras += extra
    return palavras[:_fins_de_frase(palavras)[-1]], timeout


def _ler_opcoes(texto):
    opcoes = []
    for linha in texto.splitlines():
        linha = re.sub(r"^\s*(?:\d{1,2}\s*[.):\-–]|[-*•])\s*", "", linha)
        linha = normalizar_paragrafo(linha).strip("\"'“”")
        if len(linha.split()) >= 3:
            opcoes.append(linha.split())
    return opcoes


def _prompt_frases(palavra, js, fixo, contexto):
    antes = (f"Texto do parágrafo até aqui: \"{' '.join(fixo)}\"\n\nEscreva {OPCOES_POR_PEDIDO} opções diferentes "
             f"para a PRÓXIMA frase deste parágrafo" if fixo else
             f"Escreva {OPCOES_POR_PEDIDO} opções diferentes para a PRIMEIRA frase deste parágrafo")
    if len(js) == 1:
        onde = f"fica perto da {js[0]}ª palavra da frase (pode variar de uma opção para outra)"
    else:
        lista = ", ".join(f"{j}ª" for j in js[:-1]) + f" ou {js[-1]}ª"
        onde = f"fica perto da {lista} palavra da frase (varie entre essas posições de uma opção para outra)"
    return (f"{contexto}\n\n{antes}. Cada opção é uma frase completa, natural e coerente com o texto, que usa a "
            f"palavra '{palavra}' uma única vez, escrita exatamente assim (sem mudar gênero, número ou tempo verbal), "
            f"num ponto em que essa forma fique gramaticalmente correta e faça sentido. Nas opções, a palavra "
            f"'{palavra}' {onde}. Escreva uma opção por linha, sem numeração, sem comentários e sem aspas.")


def _ler_frases(resposta, palavra):
    """[(frase, j)], com a palavra na posição j da frase."""
    opcoes = []
    for ws in _ler_opcoes(resposta):
        if _tem_comentario(" ".join(ws), palavra):
            continue
        # qualquer ocorrência serve: a decodificação só lê k
        for j in _ocorrencias(ws, palavra):
            if _emenda_ruim(ws, j):
                continue
            frase = _fechar_frase(ws)
            if j > 1:
                frase[j - 1] = frase[j - 1].lower()
            opcoes.append((frase, j))
    return opcoes


def _frase_aceitavel(gerar, frase, palavra):
    prompt = (f"Leia a frase em português: \"{' '.join(frase)}\"\n\nA frase é gramaticalmente correta e soa natural, "
              f"e a palavra '{palavra}' está bem empregada nela (no lugar certo, com sentido)? Confira com atenção as "
              f"palavras logo antes e logo depois de '{palavra}'. Responda apenas SIM ou NÃO.")
    resposta, timeout = gerar(prompt)
    return resposta.strip().upper().startswith("SIM"), timeout


def _completar(gerar, texto, contexto):
    """Continuação depois da frase-âncora."""
    n = _sorteio.randint(*FRASES_DEPOIS)
    prompt = (f"{contexto}\n\nEscreva este parágrafo em português brasileiro, em texto corrido, sem títulos, listas ou "
              f"marcações. Depois do texto que já está escrito, acrescente mais {n} frase{'s' if n > 1 else ''} e "
              f"termine o parágrafo.")
    timeout = False
    palavras = texto.split()
    for _ in range(TENTATIVAS_CONTINUACAO):
        resposta, t = gerar(prompt, prefill=texto)
        timeout = timeout or t
        cont = normalizar_paragrafo(primeiro_paragrafo(resposta))
        if cont.lower().startswith(texto.lower()):  # a LLM repetiu o texto dado
            cont = cont[len(texto):].lstrip()
        if not tem_texto(cont) or repete_inicio(cont, palavras):
            continue
        ws = cont.split()
        fins = _fins_de_frase(ws)[1:]
        if len(fins) >= n:
            ws = ws[:fins[n - 1]]
        if _tem_comentario(" ".join(ws)):
            continue
        return " ".join(ws), timeout
    return "", timeout


def _partidas(fins, b, k):
    """{j: a}: a frase-âncora vem depois da palavra b, o parágrafo começa depois da palavra a e a palavra secreta
    é a j-ésima da frase (b - a + j = k)."""
    return {k - (b - a): a for a in fins if a <= b and b - a <= k - 1}


def _ancoras(fins, k):
    """Fins de frase, primeiro os que deixam mais posições j entre 2 e 12."""
    def nota(b):
        js = _partidas(fins, b, k)
        return (sum(1 for j in js if 2 <= j <= 12), len(js), b)
    return sorted((b for b in fins if _partidas(fins, b, k)), key=nota, reverse=True)


def _sugestoes(js, pedidos):
    ordem = sorted(js, key=lambda j: (j == 1, j > 15, abs(j - J_CONFORTAVEL)))
    # evita a 1ª palavra e as posições depois da 15ª
    ordem = [j for j in ordem if 2 <= j <= 15] or ordem
    grupos = []
    for i in range(pedidos):
        inicio = (i * POSICOES_POR_PEDIDO) % len(ordem)
        grupos.append(sorted((ordem[inicio:] + ordem[:inicio])[:POSICOES_POR_PEDIDO]))
    return grupos


def _pedir_lote(gerar, prompts):
    varios = getattr(gerar, "varios", None)
    return varios(prompts) if varios else [gerar(p) for p in prompts]


def _escolher(opcoes, partidas):
    """Primeiro a palavra no meio da frase, depois algumas com ela no fim."""
    encaixes = [(frase, j) for frase, j in opcoes if j in partidas]
    _sorteio.shuffle(encaixes)
    meio = [(f, j) for f, j in encaixes if j < len(f)]
    fim = [(f, j) for f, j in encaixes if j == len(f) and _sorteio.random() < ACEITAR_PALAVRA_NO_FIM]
    return meio + fim


def _montar(gerar, fixo, frase, contexto):
    texto = " ".join(list(fixo) + list(frase))
    cont, timeout = _completar(gerar, texto, contexto)
    return (f"{texto} {cont}" if cont else texto), timeout


def gerar_paragrafo(gerar, palavra, k, contexto, feedback):
    """Devolve (parágrafo, tempo_limite_estourado). `gerar(prompt, prefill=None)` chama a LLM."""
    # minúsculas; a maiúscula só vem se a palavra abrir a frase (_fechar_frase)
    palavra = palavra.lower()
    timeout = False
    for _ in range(TENTATIVAS_INICIO):
        inicio, t = _pedir_inicio(gerar, palavra, k, contexto)
        timeout = timeout or t
        fins = _fins_de_frase(inicio)
        tarefas = []
        for b in _ancoras(fins, k)[:ANCORAS_POR_INICIO]:
            partidas = _partidas(fins, b, k)
            for js in _sugestoes(partidas, PEDIDOS_DE_OPCOES):
                tarefas.append((b, partidas, _prompt_frases(palavra, js, inicio[:b], contexto)))
        # lotes de gerar.paralelo; para na primeira opção aprovada
        tamanho_lote = max(1, getattr(gerar, "paralelo", 1))
        for i in range(0, len(tarefas), tamanho_lote):
            lote = tarefas[i:i + tamanho_lote]
            respostas = _pedir_lote(gerar, [prompt for _, _, prompt in lote])
            for (b, partidas, _), (resposta, t) in zip(lote, respostas):
                timeout = timeout or t
                for frase, j in _escolher(_ler_frases(resposta, palavra), partidas)[:FILTROS_POR_PEDIDO]:
                    ok, t = _frase_aceitavel(gerar, frase, palavra)
                    timeout = timeout or t
                    if ok:
                        MODOS.append("opcoes")
                        paragrafo, t = _montar(gerar, inicio[partidas[j]:b], frase, contexto)
                        return paragrafo, timeout or t
    MODOS.append("v2")
    paragrafo, t = v2.gerar_paragrafo(gerar, palavra, k, contexto, feedback)
    # emenda impossível ou comentário: com_senha.py tenta de novo
    ws = paragrafo.split()
    if paragrafo and (_tem_comentario(paragrafo, palavra) or (len(ws) >= k and _emenda_ruim(ws, k))):
        return "", timeout or t
    return paragrafo, timeout or t
