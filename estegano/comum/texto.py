import re


def limpar(palavra):
    return re.sub(r"[^\w]", "", palavra).lower()


def posicao(texto, palavra):
    """Posição 1-indexada da primeira ocorrência da palavra (mesma regra do OllamaChat)."""
    for i, w in enumerate(texto.split(), 1):
        if limpar(w) == palavra.lower():
            return i
    return -1


def normalizar_paragrafo(texto):
    """Remove marcações e quebras de linha para o parágrafo não quebrar a separação por \\n\\n."""
    texto = re.sub(r"[*_#`]", "", texto)
    texto = texto.replace("...", " ").replace("…", " ")
    return " ".join(texto.split())


def ler_lista_numerada(texto):
    palavras = []
    for linha in texto.splitlines():
        m = re.match(r"\s*(\d+)\s*[\.\):\-–]\s*(.+)", linha)
        if m:
            palavras.extend(m.group(2).split())
    return palavras


# ====
# Funções usadas pelo P3 v2 (as de cima ficam como estavam, para o P2 e o P3 continuarem iguais aos do benchmark)
# ====
FIM_DE_FRASE = re.compile(r"[.!?][\"'”’»)]*$")
NUMERACAO = re.compile(r"^\d{1,2}[.):\-–]?$")


def ler_lista_numerada_v2(texto):
    """Lê uma lista numerada mesmo quando o modelo põe vários itens na mesma linha ("1. Era 2. uma 3. vez").

    A versão antiga deixava passar os números do meio da linha, que entravam no texto e contavam como palavras.
    """
    texto = re.sub(r"[*_#`]", "", texto)
    texto = re.sub(r"(?:^|(?<=\s))\d{1,2}\s*[.):\-–]\s+", " ", texto)  # marcadores "3. " no início ou no meio
    palavras = []
    for w in texto.split():
        w = w.strip("\"'")
        if not w or NUMERACAO.match(w):
            continue
        if not re.search(r"\w", w) and palavras:
            palavras[-1] += w  # Pontuação sozinha numa linha ("3. .") vai para a palavra anterior
        elif re.search(r"\w", w):
            palavras.append(w)
    return palavras


def primeiro_paragrafo(texto):
    """Só o primeiro parágrafo da resposta (o modelo às vezes escreve mais de um)."""
    return texto.split("\n\n")[0]


def tem_texto(trecho, minimo=3):
    return sum(1 for w in trecho.split() if re.search(r"[^\W\d_]", w)) >= minimo


def comeca_frase_nova(continuacao):
    """True se a continuação começa com maiúscula, ou seja, abandona a frase em que a palavra secreta entrou."""
    c = continuacao.lstrip(" \"'“‘«(")
    return c[:1].isupper()


def repete_inicio(continuacao, palavras_do_paragrafo, n=3):
    """True se a continuação recomeça o parágrafo (repete as n primeiras palavras dele)."""
    inicio = [limpar(w) for w in palavras_do_paragrafo if limpar(w)][:n]
    cont = [limpar(w) for w in continuacao.split() if limpar(w)][:n]
    return len(inicio) == n and inicio == cont
