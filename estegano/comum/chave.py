import hashlib
import random
import re

SAL = b"tcc2-esteganografia-chave" # Fixo para que a mesma senha gere sempre as mesmas posições
ITERACOES_PBKDF2 = 200_000
POSICAO_MINIMA = 3
POSICAO_MAXIMA = 20


def posicoes_da_senha(senha, quantidade):
    """Deriva da senha as posições (1-indexadas) de cada palavra."""
    semente = hashlib.pbkdf2_hmac("sha256", senha.encode("utf-8"), SAL, ITERACOES_PBKDF2)
    rng = random.Random(int.from_bytes(semente, "big"))
    return [rng.randint(POSICAO_MINIMA, POSICAO_MAXIMA) for _ in range(quantidade)]


def decodificar(texto, senha):
    paragrafos = [p.strip() for p in texto.split("\n\n") if p.strip()]
    posicoes = posicoes_da_senha(senha, len(paragrafos))
    palavras = []
    for paragrafo, k in zip(paragrafos, posicoes):
        w = paragrafo.split()
        palavras.append(re.sub(r"[^\w]", "", w[k - 1]) if k <= len(w) else "[?]")
    return " ".join(palavras)
