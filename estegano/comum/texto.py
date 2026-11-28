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
