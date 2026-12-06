from estegano.comum.texto import ler_lista_numerada, normalizar_paragrafo

DESCRICAO = "Lista numerada"


def gerar_paragrafo(gerar, palavra, k, contexto, feedback):
    """Devolve (parágrafo, tempo_limite_estourado). `gerar(prompt)` chama a LLM."""
    prompt = (f"{contexto}\n\nEscreva UM parágrafo em português brasileiro, fluido e gramaticalmente correto, "
                f"com entre {k + 15} e {k + 40} palavras. FORMATO OBRIGATÓRIO: uma palavra por linha, numerada "
                f"como 'n. palavra', com a pontuação grudada na palavra. A palavra número {k} deve ser "
                f"exatamente '{palavra}' e ela não pode aparecer em outro número. Construa a frase para que "
                f"'{palavra}' faça sentido nessa posição. Responda apenas com a lista.{feedback}")
    texto, timeout = gerar(prompt)
    return normalizar_paragrafo(" ".join(ler_lista_numerada(texto))), timeout
