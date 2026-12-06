"""Endereço do Ollama: o deste computador ou o de um servidor de LLM informado por quem roda o programa."""
import sys
from urllib.parse import urlsplit, urlunsplit

AJUDA_LLM = ("onde rodar a LLM: local (Ollama deste computador) ou servidor <URL> (por exemplo, "
             "servidor http://endereco:porta/api/generate)")


def endereco_llm(escolha, url=None):
    """Devolve o endereço base do Ollama, ou None para o Ollama deste computador.

    `escolha` é "local" ou "servidor", com a URL em `url`. Também aceita a URL direto. A URL pode vir com o caminho de
    uma rota da API, como .../api/generate. Guardamos só o endereço base, que é o que o cliente do Ollama usa.
    """
    escolha = (escolha or "local").strip()
    if escolha.lower() == "local":
        return None
    if escolha.lower() == "servidor":
        if not url:
            raise ValueError("Falta a URL do servidor de LLM. Use, por exemplo, servidor http://endereco:porta/api/generate")
        escolha = url.strip()
    if not escolha.startswith(("http://", "https://")):
        raise ValueError(f"LLM inválida: {escolha!r}. Use local, ou servidor seguido da URL (http://...).")
    partes = urlsplit(escolha)
    caminho = partes.path + "/"
    if "/api/" in caminho:
        caminho = caminho[:caminho.index("/api/")]
    return urlunsplit((partes.scheme, partes.netloc, caminho.rstrip("/"), "", ""))


def perguntar_url_servidor():
    while True:
        try:
            url = input("URL do servidor de LLM (por exemplo, http://endereco:porta/api/generate): ").strip()
        except EOFError:
            sys.exit("\nFalta a URL do servidor de LLM. Use --llm servidor <URL>.")
        try:
            endereco_llm("servidor", url)
            return url
        except ValueError as e:
            print(e)


def ler_llm(valores):
    """Lê o argumento --llm do terminal (["local"], ["servidor", URL] ou [URL]) e devolve o endereço.
    Se vier só "servidor", pergunta a URL."""
    if not valores:
        return None
    if len(valores) > 2 or (len(valores) == 2 and valores[0].lower() != "servidor"):
        sys.exit(f"--llm inválido: {' '.join(valores)}. Use --llm local ou --llm servidor <URL>.")
    url = valores[1] if len(valores) == 2 else None
    if valores[0].lower() == "servidor" and not url:
        url = perguntar_url_servidor()
    try:
        return endereco_llm(valores[0], url)
    except ValueError as e:
        sys.exit(str(e))


def descricao_llm(host, com_endereco=True):
    """Texto que diz onde a LLM roda. A página pública usa com_endereco=False, para não mostrar a URL do servidor."""
    if host is None:
        return "Ollama deste computador"
    return f"Servidor de LLM ({host})" if com_endereco else "Servidor de LLM"
