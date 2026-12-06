from estegano.comum.texto import normalizar_paragrafo

DESCRICAO = "Direta (proposta original)"


def gerar_paragrafo(gerar, palavra, k, contexto, feedback):
    """Devolve (parágrafo, tempo_limite_estourado). `gerar(prompt)` chama a LLM."""
    prompt = (f"{contexto}\n\nEscreva UM parágrafo em português brasileiro, fluido e natural. "
              f"A palavra '{palavra}' deve aparecer uma única vez e ser EXATAMENTE a {k}ª palavra do "
              f"parágrafo (contando a partir de 1). O parágrafo deve ter pelo menos {k + 15} palavras. "
              f"Responda apenas com o parágrafo.{feedback}")
    texto, timeout = gerar(prompt)
    return normalizar_paragrafo(texto), timeout
