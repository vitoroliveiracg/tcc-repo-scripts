"""
P3 v2: o P3 com o começo em texto corrido e a continuação por prefill. O P4 o usa quando nada encaixa.
"""
from estegano.comum.texto import (FIM_DE_FRASE, comeca_frase_nova, ler_lista_numerada_v2, limpar,
                                  normalizar_paragrafo, primeiro_paragrafo, repete_inicio, tem_texto)

DESCRICAO = "Prefixo corrido + continuação por prefill"

TENTATIVAS_INICIO = 3        # para achar um fim de frase em k-1
TENTATIVAS_FRASE_CURTA = 5
TENTATIVAS_CONTINUACAO = 3


def _contem(palavras, palavra):
    return any(limpar(w) == palavra.lower() for w in palavras)


def _pedir_inicio(gerar, palavra, k, contexto, feedback):
    prompt = (f"{contexto}\n\nEscreva o começo deste parágrafo em português brasileiro, em texto corrido, com 2 ou 3 "
              f"frases completas e pelo menos {k + 5} palavras. Comece de um jeito diferente do parágrafo anterior, "
              f"sem repetir as primeiras palavras dele. Não use a palavra '{palavra}', listas, títulos nem "
              f"marcações. Responda apenas com o texto.{feedback}")
    texto, timeout = gerar(prompt)
    palavras = normalizar_paragrafo(primeiro_paragrafo(texto)).split()
    for _ in range(2):  # começo curto: a LLM continua o próprio texto
        if len(palavras) >= k - 1 or not palavras:
            break
        extra, t = gerar(prompt, prefill=" ".join(palavras))
        timeout = timeout or t
        palavras += normalizar_paragrafo(primeiro_paragrafo(extra)).split()
    return palavras, timeout


def _frase_de_tamanho(gerar, palavra, r, fixo, contexto):
    """Frase de r palavras, em lista numerada."""
    antes = (f"Texto do parágrafo até aqui: \"{' '.join(fixo)}\"\n\nEscreva a próxima frase deste parágrafo"
             if fixo else "Escreva a primeira frase deste parágrafo")
    prompt = (f"{contexto}\n\n{antes}: uma frase curta e completa, com EXATAMENTE {r} palavra{'s' if r > 1 else ''}, "
              f"terminando com ponto final. Não use a palavra '{palavra}'. Escreva UMA ÚNICA palavra em cada linha, "
              f"numerada, como neste exemplo de 3 palavras:\n1. A\n2. noite\n3. caiu.\n"
              f"Responda apenas com a lista de {r} linha{'s' if r > 1 else ''}.")
    timeout = False
    for _ in range(TENTATIVAS_FRASE_CURTA):
        resposta, t = gerar(prompt)
        timeout = timeout or t
        ws = ler_lista_numerada_v2(resposta)
        if len(ws) != r or _contem(ws, palavra):
            continue
        ws[0] = ws[0][:1].upper() + ws[0][1:]
        if not FIM_DE_FRASE.search(ws[-1]):
            ws[-1] = ws[-1].rstrip(",;:—–-") + "."
        return ws, timeout
    return None, timeout


def _inicio_terminando_em_frase(gerar, palavra, k, contexto, feedback):
    """k-1 palavras terminadas num fim de frase."""
    timeout = False
    candidatos = []
    for _ in range(TENTATIVAS_INICIO):
        ws, t = _pedir_inicio(gerar, palavra, k, contexto, feedback)
        timeout = timeout or t
        if len(ws) < k - 1 or _contem(ws[:k - 1], palavra):
            continue
        if FIM_DE_FRASE.search(ws[k - 2]):
            return ws[:k - 1], timeout
        candidatos.append(ws)
    if not candidatos:
        return None, timeout
    # o fim de frase mais perto de k-1 pede a menor frase curta
    melhor = None
    for ws in candidatos:
        fins = [i for i in range(k - 2) if FIM_DE_FRASE.search(ws[i])]
        fixo = ws[:fins[-1] + 1] if fins else []
        if melhor is None or len(fixo) > len(melhor[0]):
            melhor = (fixo, ws)
    fixo, ws = melhor
    frase, t = _frase_de_tamanho(gerar, palavra, (k - 1) - len(fixo), fixo, contexto)
    timeout = timeout or t
    if frase is not None:
        return fixo + frase, timeout
    # sem a frase curta, a palavra fica no meio da frase
    return ws[:k - 1], timeout


# Após palavra com maiúscula, só estas recusam a continuação (outra pode ser nome próprio: "Projeto Aurora")
ABREM_FRASE = {"o", "a", "os", "as", "um", "uma", "uns", "umas", "ele", "ela", "eles", "elas", "eu", "nós", "você",
               "este", "esta", "esse", "essa", "isso", "isto", "aquele", "aquela", "mas", "e", "porém", "contudo",
               "no", "na", "nos", "nas", "em", "de", "do", "da", "com", "por", "para", "se", "quando", "enquanto",
               "depois", "antes", "então", "assim", "ainda", "já", "seu", "sua", "meu", "minha", "nosso", "nossa",
               "cada", "todo", "toda", "todos", "todas", "há", "era", "foi", "é", "não", "sim", "agora", "hoje"}


def _abandona_frase(continuacao, palavra):
    """True se a continuação deixa a palavra solta."""
    if not comeca_frase_nova(continuacao):
        return False
    if not palavra[:1].isupper():
        return True
    return limpar(continuacao.split()[0]) in ABREM_FRASE


def _continuar(gerar, palavra, prefixo, contexto):
    """Continuação depois da palavra secreta."""
    inicio = " ".join(prefixo + [palavra])
    prompt = (f"{contexto}\n\nEscreva este parágrafo em português brasileiro, em texto corrido, com 3 a 5 frases, sem "
              f"títulos, listas ou marcações. A palavra '{palavra}' aparece uma única vez, no ponto em que já está.")
    timeout = False
    for _ in range(TENTATIVAS_CONTINUACAO):
        resposta, t = gerar(prompt, prefill=inicio)
        timeout = timeout or t
        if resposta[:1].isalnum():
            continue  # a LLM emendou letras na palavra secreta ("reunião" + "es")
        cont = normalizar_paragrafo(primeiro_paragrafo(resposta))
        for eco in (inicio, " ".join(prefixo)):  # alguns modelos repetem o texto dado antes de continuar
            if eco and cont.lower().startswith(eco.lower()):
                cont = cont[len(eco):].lstrip()
        if (not tem_texto(cont) or cont[:1] in "-–—" or _abandona_frase(cont, palavra)
                or repete_inicio(cont, prefixo + [palavra])):
            continue
        return cont, timeout
    return "", timeout


def gerar_paragrafo(gerar, palavra, k, contexto, feedback):
    """Devolve (parágrafo, tempo_limite_estourado). `gerar(prompt, prefill=None)` chama a LLM."""
    timeout = False
    prefixo = []
    palavra_no_texto = palavra
    if k > 1:
        if palavra[:1].isupper():
            prefixo, timeout = _inicio_terminando_em_frase(gerar, palavra, k, contexto, feedback)
            if prefixo is None:
                return "", timeout
        else:
            ws, timeout = _pedir_inicio(gerar, palavra, k, contexto, feedback)
            if len(ws) < k - 1 or _contem(ws[:k - 1], palavra):
                return "", timeout  # começo curto ou já com a palavra: com_senha.py tenta de novo
            prefixo = ws[:k - 1]
            if FIM_DE_FRASE.search(prefixo[-1]):
                # o corte caiu num fim de frase: a palavra abre a frase seguinte
                palavra_no_texto = palavra[:1].upper() + palavra[1:]
    elif k == 1:
        palavra_no_texto = palavra[:1].upper() + palavra[1:]
    continuacao, t = _continuar(gerar, palavra_no_texto, prefixo, contexto)
    timeout = timeout or t
    if not continuacao:
        return "", timeout
    separador = "" if continuacao[0] in ",.;:!?)" else " "
    return f"{' '.join(prefixo + [palavra_no_texto])}{separador}{continuacao}", timeout
