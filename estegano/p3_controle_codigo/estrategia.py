import re

from estegano.comum.texto import ler_lista_numerada, limpar, normalizar_paragrafo

DESCRICAO = "Prefixo pelo código + continuação"


def gerar_paragrafo(gerar, palavra, k, contexto, feedback):
    """Devolve (parágrafo, tempo_limite_estourado). `gerar(prompt)` chama o LLM."""
    prefixo = []
    timeout = False
    if k > 1:
        prompt = (f"{contexto}\n\nEscreva o INÍCIO de um parágrafo em português brasileiro com exatamente "
                  f"{k - 1} palavras. FORMATO OBRIGATÓRIO: uma palavra por linha, numerada como 'n. palavra'. "
                  f"O trecho deve terminar de forma que a próxima palavra, que você NÃO deve escrever, seja "
                  f"'{palavra}' e a frase continue fazendo sentido. Responda apenas com a lista.{feedback}")
        texto, timeout = gerar(prompt)
        prefixo = [w for w in (re.sub(r"[*_#`]", "", w) for w in ler_lista_numerada(texto)) if w]
        if len(prefixo) < (k - 1) // 2:
            # O modelo ignorou o formato numerado: aproveita o texto corrido
            prefixo = normalizar_paragrafo(texto).split()
        # Início curto: pede mais texto até completar k-1 palavras, em vez de descartar a tentativa
        for _ in range(2):
            if len(prefixo) >= k - 1:
                break
            prompt = (f"{contexto}\n\nContinue o texto abaixo com mais algumas palavras, sem repeti-lo e sem "
                      f"usar a palavra '{palavra}'. Responda apenas com a continuação.\n\nTEXTO: {' '.join(prefixo)}")
            extra, t = gerar(prompt)
            timeout = timeout or t
            prefixo += normalizar_paragrafo(extra).split()
        if len(prefixo) < k - 1 or any(limpar(w) == palavra.lower() for w in prefixo[:k - 1]):
            return "", timeout # Ainda curto ou já contém a palavra: tenta de novo
        prefixo = prefixo[:k - 1]
    inicio = " ".join(prefixo + [palavra])
    prompt = (f"{contexto}\n\nO parágrafo abaixo foi interrompido. Escreva APENAS a continuação, a partir da "
              f"palavra seguinte, completando-o com 2 a 4 frases. Não repita nada do texto dado, não use "
              f"reticências e não use a palavra '{palavra}' de novo.\n\nTEXTO: {inicio}")
    timeout_cont = False
    for _ in range(2): # Continuação vazia: tenta mais uma vez antes de descartar
        continuacao, t = gerar(prompt)
        timeout_cont = timeout_cont or t
        continuacao = normalizar_paragrafo(continuacao)
        # Alguns modelos repetem o texto dado antes de continuar
        for eco in (inicio, " ".join(prefixo)):
            if eco and continuacao.lower().startswith(eco.lower()):
                continuacao = continuacao[len(eco):].lstrip()
        if continuacao:
            break
    if not continuacao:
        return "", timeout or timeout_cont
    separador = "" if continuacao[0] in ",.;:!?" else " "
    return f"{inicio}{separador}{continuacao}", timeout or timeout_cont
