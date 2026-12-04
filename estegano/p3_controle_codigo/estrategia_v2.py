"""
P3 v2: a senha define a posição k e o programa coloca a palavra nela, como no P3. A chave, as posições e a
decodificação não mudam. Mudam três coisas, a partir do diagnóstico de 2026-11-30
(repo_scripts/04_benchmark/analise_emendas_p3.py no repositório do TCC):

1. o início do parágrafo é pedido em texto corrido, e não em lista numerada. No P3, a lista deixava o início
   telegráfico (5,5 palavras por frase) e às vezes os números vazavam para o texto (16,7% dos parágrafos);
2. a continuação é feita por prefill: o parágrafo parcial, terminado na palavra secreta, vai como começo da
   resposta da LLM, que só completa o texto. No P3, a continuação era pedida por instrução e, em 40,7% das
   inserções, começava uma frase nova e deixava a palavra solta. Continuações que começam com maiúscula,
   recomeçam o parágrafo ou vêm vazias são descartadas e pedidas de novo;
3. se a palavra secreta começa com letra maiúscula, ela abre uma frase. O programa procura um início em que a
   palavra k-1 termine uma frase e, se nenhum servir, completa o trecho com uma frase curta de tamanho exato.
"""
from estegano.comum.texto import (FIM_DE_FRASE, comeca_frase_nova, ler_lista_numerada_v2, limpar,
                                  normalizar_paragrafo, primeiro_paragrafo, repete_inicio, tem_texto)

DESCRICAO = "Prefixo corrido + continuação por prefill"

TENTATIVAS_INICIO = 3        # inícios pedidos para achar um fim de frase na posição k-1 (palavra maiúscula)
TENTATIVAS_FRASE_CURTA = 5   # pedidos da frase curta de tamanho exato (cada pedido acerta em cerca de 50% das vezes)
TENTATIVAS_CONTINUACAO = 3


def _contem(palavras, palavra):
    return any(limpar(w) == palavra.lower() for w in palavras)


def _pedir_inicio(gerar, palavra, k, contexto, feedback):
    """Pede o começo do parágrafo em texto corrido, com pelo menos k-1 palavras."""
    prompt = (f"{contexto}\n\nEscreva o começo deste parágrafo em português brasileiro, em texto corrido, com 2 ou 3 "
              f"frases completas e pelo menos {k + 5} palavras. Comece de um jeito diferente do parágrafo anterior, "
              f"sem repetir as primeiras palavras dele. Não use a palavra '{palavra}', listas, títulos nem "
              f"marcações. Responda apenas com o texto.{feedback}")
    texto, timeout = gerar(prompt)
    palavras = normalizar_paragrafo(primeiro_paragrafo(texto)).split()
    for _ in range(2):  # Início curto: o modelo continua o próprio texto (prefill)
        if len(palavras) >= k - 1 or not palavras:
            break
        extra, t = gerar(prompt, prefill=" ".join(palavras))
        timeout = timeout or t
        palavras += normalizar_paragrafo(primeiro_paragrafo(extra)).split()
    return palavras, timeout


def _frase_de_tamanho(gerar, palavra, r, fixo, contexto):
    """Pede uma frase completa com exatamente r palavras (lista numerada curta, fácil de contar)."""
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
    """Devolve k-1 palavras cuja última termina uma frase, para a palavra secreta abrir a frase seguinte."""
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
    # Usa o início cujo último fim de frase antes de k-1 está mais perto dela: a frase curta que falta é a menor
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
    # Último recurso: corta como no caso comum, e a palavra fica no meio da frase (como um nome próprio)
    return ws[:k - 1], timeout


# Palavras que costumam abrir uma frase nova. Se a continuação começa com uma delas em maiúscula, ela abandonou a
# frase da palavra secreta. Outras maiúsculas depois de uma palavra com inicial maiúscula podem ser um nome próprio
# ("Projeto Aurora"), e aí a continuação é aceita.
ABREM_FRASE = {"o", "a", "os", "as", "um", "uma", "uns", "umas", "ele", "ela", "eles", "elas", "eu", "nós", "você",
               "este", "esta", "esse", "essa", "isso", "isto", "aquele", "aquela", "mas", "e", "porém", "contudo",
               "no", "na", "nos", "nas", "em", "de", "do", "da", "com", "por", "para", "se", "quando", "enquanto",
               "depois", "antes", "então", "assim", "ainda", "já", "seu", "sua", "meu", "minha", "nosso", "nossa",
               "cada", "todo", "toda", "todos", "todas", "há", "era", "foi", "é", "não", "sim", "agora", "hoje"}


def _abandona_frase(continuacao, palavra):
    """True se a continuação começa uma frase nova e deixa a palavra secreta solta."""
    if not comeca_frase_nova(continuacao):
        return False
    if not palavra[:1].isupper():
        return True
    return limpar(continuacao.split()[0]) in ABREM_FRASE


def _continuar(gerar, palavra, prefixo, contexto):
    """Completa o parágrafo a partir da palavra secreta. Devolve (continuação ou "", tempo_limite_estourado)."""
    inicio = " ".join(prefixo + [palavra])
    prompt = (f"{contexto}\n\nEscreva este parágrafo em português brasileiro, em texto corrido, com 3 a 5 frases, sem "
              f"títulos, listas ou marcações. A palavra '{palavra}' aparece uma única vez, no ponto em que já está.")
    timeout = False
    for _ in range(TENTATIVAS_CONTINUACAO):
        resposta, t = gerar(prompt, prefill=inicio)
        timeout = timeout or t
        if resposta[:1].isalnum():
            continue  # O modelo emendou letras na palavra secreta (por exemplo, "reunião" + "es")
        cont = normalizar_paragrafo(primeiro_paragrafo(resposta))
        for eco in (inicio, " ".join(prefixo)):  # Alguns modelos repetem o texto dado antes de continuar
            if eco and cont.lower().startswith(eco.lower()):
                cont = cont[len(eco):].lstrip()
        if (not tem_texto(cont) or cont[:1] in "-–—" or _abandona_frase(cont, palavra)
                or repete_inicio(cont, prefixo + [palavra])):
            continue
        return cont, timeout
    return "", timeout


def gerar_paragrafo(gerar, palavra, k, contexto, feedback):
    """Devolve (parágrafo, tempo_limite_estourado). `gerar(prompt, prefill=None)` chama o LLM."""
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
                return "", timeout  # Início curto ou já com a palavra: o laço comum tenta de novo
            prefixo = ws[:k - 1]
            if FIM_DE_FRASE.search(prefixo[-1]):
                # O corte caiu num fim de frase: a palavra abre a frase seguinte, então ganha inicial maiúscula
                palavra_no_texto = palavra[:1].upper() + palavra[1:]
    elif k == 1:
        palavra_no_texto = palavra[:1].upper() + palavra[1:]
    continuacao, t = _continuar(gerar, palavra_no_texto, prefixo, contexto)
    timeout = timeout or t
    if not continuacao:
        return "", timeout
    separador = "" if continuacao[0] in ",.;:!?)" else " "
    return f"{' '.join(prefixo + [palavra_no_texto])}{separador}{continuacao}", timeout
