import re


def limpar(palavra):
    return re.sub(r"[^\w]", "", palavra).lower()


def posicao(texto, palavra):
    """Posição (1-indexada) da primeira ocorrência."""
    for i, w in enumerate(texto.split(), 1):
        if limpar(w) == palavra.lower():
            return i
    return -1


def normalizar_paragrafo(texto):
    """Tira marcações e quebras de linha."""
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


# Usadas pelo P3 v2 e pelo P4
FIM_DE_FRASE = re.compile(r"[.!?][\"'”’»)]*$")
NUMERACAO = re.compile(r"^\d{1,2}[.):\-–]?$")


def ler_lista_numerada_v2(texto):
    """Aceita vários itens por linha ("1. Era 2. uma")."""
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
    return texto.split("\n\n")[0]


def tem_texto(trecho, minimo=3):
    return sum(1 for w in trecho.split() if re.search(r"[^\W\d_]", w)) >= minimo


def comeca_frase_nova(continuacao):
    """True se a continuação começa com maiúscula."""
    c = continuacao.lstrip(" \"'“‘«(")
    return c[:1].isupper()


def repete_inicio(continuacao, palavras_do_paragrafo, n=3):
    """True se a continuação repete o início do parágrafo."""
    inicio = [limpar(w) for w in palavras_do_paragrafo if limpar(w)][:n]
    cont = [limpar(w) for w in continuacao.split() if limpar(w)][:n]
    return len(inicio) == n and inicio == cont
