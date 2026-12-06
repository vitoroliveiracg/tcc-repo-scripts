import hashlib
import random
import re

SAL = b"tcc2-esteganografia-chave" # Fixo para que a mesma senha gere sempre as mesmas posições
ITERACOES_PBKDF2 = 200_000
POSICAO_MINIMA = 3
POSICAO_MAXIMA = 20


def posicoes_da_senha(senha, quantidade, maximo=POSICAO_MAXIMA):
    """Posições (1-indexadas) de cada palavra, derivadas da senha."""
    semente = hashlib.pbkdf2_hmac("sha256", senha.encode("utf-8"), SAL, ITERACOES_PBKDF2)
    rng = random.Random(int.from_bytes(semente, "big"))
    return [rng.randint(POSICAO_MINIMA, maximo) for _ in range(quantidade)]


def decodificar(texto, senha, maximo=POSICAO_MAXIMA):
    """`maximo` é o da codificação. A mensagem volta em minúsculas."""
    paragrafos = [p.strip() for p in texto.split("\n\n") if p.strip()]
    posicoes = posicoes_da_senha(senha, len(paragrafos), maximo)
    palavras = []
    for paragrafo, k in zip(paragrafos, posicoes):
        w = paragrafo.split()
        palavras.append(re.sub(r"[^\w]", "", w[k - 1]).lower() if k <= len(w) else "[?]")
    return " ".join(palavras)
