"""
P4 (frase-âncora): a senha define a posição k, como no P3. A chave, as posições e a decodificação não mudam.

No P3 e no P3 v2, a LLM escreve o começo do parágrafo sem saber da palavra secreta, e o programa corta esse começo
na palavra k-1 e encaixa a palavra ali. A frase em que a palavra entra não foi escrita para ela, e a emenda aparece
("precisava na força"). No P4, quem escreve a frase em volta da palavra é a LLM, e o programa só escolhe:

1. a LLM escreve o começo do parágrafo em frases completas, sem a palavra (frases S1, S2, ..., Sm);
2. a LLM escreve várias opções da frase seguinte (a frase-âncora), já com a palavra, em texto corrido, onde a
   palavra fizer sentido;
3. o programa procura uma opção e um ponto de partida que encaixem: o parágrafo pode começar em S1, S2, ... ou na
   própria frase-âncora. Se a palavra é a j-ésima da opção e as frases de Si até Sb somam k-j palavras, a palavra
   cai na posição k. A frase-âncora vem sempre logo depois da frase que a LLM viu antes dela, então a ligação
   entre as duas continua natural; só as primeiras frases do começo podem ser descartadas;
4. um filtro da própria LLM confere se a frase escolhida ficou natural;
5. a LLM continua o parágrafo depois do ponto final da frase-âncora (prefill), então não há emenda no meio de frase.

Para a palavra não deixar padrões, as posições vão de 3 a 80 (e não de 3 a 20), a continuação tem de 1 a 4 frases
(sorteado) e as opções com a palavra no fim da frase só são aceitas às vezes (veja as constantes abaixo).

Se nenhuma opção encaixar, o programa usa o P3 v2 (corte e continuação) como último recurso. Há também um recurso
intermediário, desligado (TENTATIVAS_NUMERADA = 0): a frase em lista numerada, com a palavra na linha pedida e
aprovada pelo filtro. Ele acerta mais a posição, mas força a palavra onde ela não cabe. `MODOS` guarda qual recurso
resolveu cada parágrafo, para a análise.
"""
import random
import re

from estegano.comum.texto import (FIM_DE_FRASE, ler_lista_numerada_v2, limpar, normalizar_paragrafo,
                                  primeiro_paragrafo, repete_inicio, tem_texto)
from estegano.p3_controle_codigo import estrategia_v2 as v2

DESCRICAO = "Frase-âncora: a LLM escreve a frase com a palavra e o código escolhe a que encaixa"

TENTATIVAS_INICIO = 4     # começos de parágrafo pedidos no primeiro recurso
ANCORAS_POR_INICIO = 2    # pontos do começo (fins de frase) depois dos quais a frase-âncora é pedida
PEDIDOS_DE_OPCOES = 2     # pedidos de opções por ponto
OPCOES_POR_PEDIDO = 8     # opções de frase pedidas de uma vez
FILTROS_POR_PEDIDO = 3    # opções que encaixam e passam pelo filtro de naturalidade, no máximo, por pedido
# Pedidos da frase em lista numerada no segundo recurso. Desligado (0): na sonda de 2026-12-02, as frases da lista
# que passaram pelo filtro ainda forçavam a palavra ("eu me aventurei, chave cansado"). Para religar, use 2.
TENTATIVAS_NUMERADA = 0
TENTATIVAS_CONTINUACAO = 3
J_CONFORTAVEL = 6         # posição da palavra na frase pedida como referência (frases nem curtas nem longas)

# Aceleração (2026-12-03). Na medição de 2026-12-02, 61% do tempo do P4 ia para os pedidos de opções: quase 6 por
# parágrafo, porque na maioria nenhuma opção encaixava. Duas mudanças aumentam os encaixes por pedido:
# - começo com frases curtas (5 a 12 palavras): mais fins de frase, logo mais pontos de partida e mais posições j
#   que servem;
# - posições sugeridas variadas: cada pedido sugere 3 posições diferentes que servem, e não uma só, e os pedidos do
#   mesmo ponto sugerem posições diferentes entre si.
# A terceira mudança é fazer os pedidos de opções ao mesmo tempo (gerar.varios, em com_senha.py).
INICIO_COM_FRASES_CURTAS = True
VARIAR_POSICAO_SUGERIDA = True
POSICOES_POR_PEDIDO = 3

# Faixa de posições: 3 a 80, e não 3 a 20 como no P1, P2 e P3. Com 3 a 20, a palavra ficava sempre no primeiro
# terço do parágrafo (em média a 16% dele, no máximo a 33%, nos textos de teste de 2026-12-02), um padrão que ajuda
# a achá-la. A decodificação precisa usar a mesma faixa (posicao_maxima em com_senha.py).
POSICAO_MAXIMA = 80
# Depois da frase-âncora vêm de 1 a 4 frases (sorteado), para a palavra também poder ficar perto do fim do parágrafo.
FRASES_DEPOIS = (1, 4)
# No texto comum, cerca de 5% das palavras fecham a frase. Nas frases-âncora, a palavra secreta fechava a frase em
# 16% das vezes (2026-12-02), porque a LLM gosta de pôr a palavra pedida no fim. Por isso, uma opção com a palavra
# no fim só é aceita com esta probabilidade, e as opções com a palavra no meio têm preferência.
ACEITAR_PALAVRA_NO_FIM = 0.3

# Palavras com letra maiúscula (2026-12-03). Uma palavra que o usuário escreveu com maiúscula ("Reunião", "Central")
# ficava estranha no meio da frase ("preparar para a Reunião com o professor"): 9 dos 20 parágrafos da mensagem M4
# nos textos de teste.
#
# Solução adotada (PALAVRA_EM_MINUSCULAS): o método ignora maiúsculas e minúsculas. A LLM recebe a palavra em
# minúsculas e a usa onde fizer sentido; se a palavra abrir uma frase, ganha a maiúscula. A decodificação devolve a
# mensagem em minúsculas. O custo: um nome próprio de verdade ("Brasil") também fica em minúsculas no meio da frase.
PALAVRA_EM_MINUSCULAS = True
#
# Tentativa anterior, desligada (MAIUSCULA_NO_INICIO_DA_FRASE): manter a maiúscula e pôr a palavra sempre na abertura
# da frase-âncora, como 1ª palavra ("Central para essa mudança é...") ou depois de um artigo ou contração ("A
# Biblioteca...", "Na Reunião..."). Para a palavra cair na posição k, a frase anterior precisa terminar na palavra k-j
# do parágrafo (j = 1 ou 2); se nenhum fim de frase do começo cair ali, a LLM escreve opções de uma frase-ponte, sem a
# palavra, e o programa escolhe a que tem o tamanho que falta (entre PONTE_MIN e PONTE_MAX palavras). Nos 4 textos da
# M4 (só com j = 1), todas as mensagens foram decodificadas, mas várias frases ficaram forçadas: sem o artigo, a LLM
# soltava o substantivo com uma vírgula ("Biblioteca, um espaço onde...", "Reunião, um murmúrio de vozes se elevou").
# A variante com artigo (j = 2) não chegou a ser testada com a LLM.
MAIUSCULA_NO_INICIO_DA_FRASE = False
PONTE_MIN, PONTE_MAX = 2, 30  # 2: com k = 3, a ponte é uma primeira frase curta ("Era cedo.")
ABERTURAS = {"a", "o", "as", "os", "na", "no", "nas", "nos", "da", "do", "das", "dos", "à", "ao", "às", "aos",
             "pela", "pelo", "pelas", "pelos", "uma", "um", "essa", "esse", "esta", "este", "aquela", "aquele",
             "nessa", "nesse", "nesta", "neste", "naquela", "naquele", "sua", "seu", "nossa", "nosso", "cada", "toda",
             "todo"}  # Palavras que podem vir antes da palavra secreta na abertura da frase (j = 2)

MODOS = []  # "opcoes", "maiuscula", "maiuscula_ponte", "lista" ou "v2": o recurso que resolveu cada parágrafo
_sorteio = random.Random()


# ====
# Utilitários
# ====
def _ocorrencias(palavras, palavra):
    return [i for i, w in enumerate(palavras, 1) if limpar(w) == palavra.lower()]


def _fins_de_frase(palavras):
    """Fronteiras de frase: 0 e cada posição (número de palavras) em que uma frase termina."""
    return [0] + [i for i, w in enumerate(palavras, 1) if FIM_DE_FRASE.search(w)]


def _tem_maiuscula(palavra):
    return palavra != palavra.lower()


def _fechar_frase(ws):
    """Primeira letra maiúscula e ponto final, se faltar. Uma primeira palavra que já tem maiúscula no meio
    ("iPhone") fica como está."""
    ws = list(ws)
    if not _tem_maiuscula(ws[0][1:]):
        ws[0] = ws[0][:1].upper() + ws[0][1:]
    if not FIM_DE_FRASE.search(ws[-1]):
        ws[-1] = ws[-1].rstrip(",;:—–-") + "."
    return ws


def _copia(palavras, anterior, n=5):
    """True se as n primeiras palavras do começo aparecem seguidas no parágrafo anterior (a LLM copiou o texto)."""
    inicio = [limpar(w) for w in palavras[:n]]
    return len(inicio) == n and any(anterior[i:i + n] == inicio for i in range(len(anterior) - n + 1))


# ====
# Pedidos à LLM
# ====
def _pedir_inicio(gerar, palavra, k, contexto):
    """Começo do parágrafo em frases completas, cortado no último fim de frase. Frases de tamanhos variados dão
    mais pontos de partida possíveis. Com k grande, o começo é maior (mais frases) e, se vier curto, a LLM continua o
    próprio texto (prefill)."""
    if INICIO_COM_FRASES_CURTAS:
        frases = max(4, (k + 5) // 9 + 1)
        tamanho = "curtas e médias, de 5 a 12 palavras cada"
    else:
        frases = max(3, (k + 5) // 12 + 1)
        tamanho = "de tamanhos variados (algumas curtas)"
    prompt = (f"{contexto}\n\nEscreva o começo deste parágrafo em português brasileiro, em texto corrido, com {frases} "
              f"ou {frases + 1} frases completas {tamanho}, e pelo menos {k + 5} palavras no total. Comece de um "
              f"jeito diferente do parágrafo anterior. Não use a palavra '{palavra}', listas, títulos nem marcações. "
              f"Responda apenas com o texto.")
    anterior = re.search(r'Parágrafo anterior, para dar continuidade: "(.*)"$', contexto, re.S)
    anterior = [limpar(w) for w in anterior.group(1).split()] if anterior else []
    timeout, palavras = False, []
    for _ in range(2):
        texto, t = gerar(prompt)
        timeout = timeout or t
        palavras = normalizar_paragrafo(primeiro_paragrafo(texto)).split()
        if not _copia(palavras, anterior):
            break
    for _ in range(3):  # Começo curto para o k pedido: a LLM continua o próprio texto
        if len(palavras) >= k + 5 or not palavras:
            break
        extra, t = gerar(prompt, prefill=" ".join(palavras))
        timeout = timeout or t
        extra = normalizar_paragrafo(primeiro_paragrafo(extra)).split()
        if not extra:
            break
        palavras += extra
    return palavras[:_fins_de_frase(palavras)[-1]], timeout


def _ler_opcoes(texto, minimo=3):
    """Uma frase por linha (com pelo menos `minimo` palavras), sem a numeração, os marcadores e as aspas que a LLM
    costuma pôr."""
    opcoes = []
    for linha in texto.splitlines():
        linha = re.sub(r"^\s*(?:\d{1,2}\s*[.):\-–]|[-*•])\s*", "", linha)
        linha = normalizar_paragrafo(linha).strip("\"'“”")
        if len(linha.split()) >= minimo:
            opcoes.append(linha.split())
    return opcoes


def _prompt_frases(palavra, js, fixo, contexto):
    """Pedido de várias opções da próxima frase, com a palavra perto de uma das posições js."""
    antes = (f"Texto do parágrafo até aqui: \"{' '.join(fixo)}\"\n\nEscreva {OPCOES_POR_PEDIDO} opções diferentes "
             f"para a PRÓXIMA frase deste parágrafo" if fixo else
             f"Escreva {OPCOES_POR_PEDIDO} opções diferentes para a PRIMEIRA frase deste parágrafo")
    if len(js) == 1:
        onde = f"fica perto da {js[0]}ª palavra da frase (pode variar de uma opção para outra)"
    else:
        lista = ", ".join(f"{j}ª" for j in js[:-1]) + f" ou {js[-1]}ª"
        onde = f"fica perto da {lista} palavra da frase (varie entre essas posições de uma opção para outra)"
    return (f"{contexto}\n\n{antes}. Cada opção é uma frase completa, natural e coerente com o texto, que usa a "
            f"palavra '{palavra}' uma única vez, escrita exatamente assim (sem mudar gênero, número ou tempo verbal), "
            f"num ponto em que essa forma fique gramaticalmente correta e faça sentido. Nas opções, a palavra "
            f"'{palavra}' {onde}. Escreva uma opção por linha, sem numeração, sem comentários e sem aspas.")


def _prompt_frases_no_inicio(palavra, js, fixo, contexto):
    """Pedido de várias opções da próxima frase com a palavra na abertura (palavras com maiúscula). js diz as
    formas que servem: 1 (a palavra abre a frase) e/ou 2 (artigo ou contração + a palavra)."""
    if js == {1}:
        como = f"COMEÇA com a palavra '{palavra}'"
    elif js == {2}:
        como = f"COMEÇA com um artigo ou contração seguido da palavra '{palavra}' (por exemplo, \"A {palavra}\" ou " \
               f"\"Na {palavra}\")"
    else:
        como = (f"COMEÇA com a palavra '{palavra}' ou com um artigo ou contração seguido dela (por exemplo, "
                f"\"A {palavra}\" ou \"Na {palavra}\")")
    return (f"{contexto}\n\nTexto do parágrafo até aqui: \"{' '.join(fixo)}\"\n\nEscreva {OPCOES_POR_PEDIDO} opções "
            f"diferentes para a PRÓXIMA frase deste parágrafo. Cada opção é uma frase completa, natural e coerente com "
            f"o texto, que {como}, com a palavra escrita exatamente assim, sem vírgula logo depois dela e sem "
            f"repeti-la. Escreva uma opção por linha, sem numeração, sem comentários e sem aspas.")


def _prompt_ponte(palavra, tamanhos, fixo, contexto):
    """Pedido de várias opções da próxima frase, sem a palavra, com os tamanhos que servem para a frase-ponte."""
    lista = (", ".join(str(t) for t in tamanhos[:-1]) + f" ou {tamanhos[-1]}") if len(tamanhos) > 1 \
        else str(tamanhos[0])
    antes = (f"Texto do parágrafo até aqui: \"{' '.join(fixo)}\"\n\nEscreva {OPCOES_POR_PEDIDO} opções diferentes "
             f"para a PRÓXIMA frase deste parágrafo" if fixo else
             f"Escreva {OPCOES_POR_PEDIDO} opções diferentes para a PRIMEIRA frase deste parágrafo")
    return (f"{contexto}\n\n{antes}. Cada opção é uma frase completa, natural e coerente com o texto, sem a palavra "
            f"'{palavra}', com cerca de {lista} palavras (varie o tamanho de uma opção para outra). Escreva uma opção "
            f"por linha, sem numeração, sem comentários e sem aspas.")


def _ler_frases(resposta, palavra):
    """Devolve [(frase, j_obtido)] de todas as opções da resposta que têm a palavra."""
    opcoes = []
    for ws in _ler_opcoes(resposta):
        ocorr = _ocorrencias(ws, palavra)
        if ocorr:
            ws = _fechar_frase(ws)
            if PALAVRA_EM_MINUSCULAS and ocorr[0] > 1:
                ws[ocorr[0] - 1] = ws[ocorr[0] - 1].lower()  # No meio da frase, a palavra fica em minúsculas
            opcoes.append((ws, ocorr[0]))
    return opcoes


def _frase_numerada(gerar, palavra, j, fixo, contexto):
    """Pede a próxima frase com uma palavra por linha, numerada, e a palavra secreta na linha j.

    Numa sonda (2026-12-02), esse formato pôs a palavra na posição pedida em 10 de 16 pedidos no gemma3:4b e em
    14 de 16 no gemma2:9b, contra 5 e 6 de 16 com o pedido em texto corrido. Mas a LLM às vezes força a palavra na
    linha pedida mesmo que a frase fique errada ("a galeria era projeto estranho"), por isso ele é só o segundo
    recurso e passa pelo filtro.
    """
    antes = (f"Texto do parágrafo até aqui: \"{' '.join(fixo)}\"\n\nEscreva a PRÓXIMA frase deste parágrafo"
             if fixo else "Escreva a PRIMEIRA frase deste parágrafo")
    prompt = (f"{contexto}\n\n{antes}: uma frase completa, natural e coerente com o texto, em que a palavra "
              f"'{palavra}' é a palavra número {j} da frase. Escreva UMA ÚNICA palavra em cada linha, numerada "
              f"(1., 2., 3., ...), até o fim da frase. A linha {j} deve ser exatamente '{palavra}'. "
              f"Responda apenas com a lista.")
    resposta, timeout = gerar(prompt)
    ws = ler_lista_numerada_v2(resposta)
    ocorr = _ocorrencias(ws, palavra)
    if not ocorr or ocorr[0] != j:
        return None, timeout
    # Fica até o primeiro fim de frase depois da palavra (a lista às vezes segue por várias frases)
    fim = next((i for i in range(j - 1, len(ws)) if FIM_DE_FRASE.search(ws[i])), len(ws) - 1)
    return _fechar_frase(ws[:fim + 1]), timeout


def _frase_aceitavel(gerar, frase, palavra):
    """A LLM confere se a frase com a palavra secreta ficou natural. Numa sonda (2026-12-02), o filtro aceitou as 10
    frases boas e recusou cerca de metade das forçadas: ele não pega todas, mas tira as piores."""
    prompt = (f"Leia a frase em português: \"{' '.join(frase)}\"\n\nA frase é gramaticalmente correta e soa natural, "
              f"e a palavra '{palavra}' está bem empregada nela (no lugar certo, com sentido)? Responda apenas SIM ou "
              f"NÃO.")
    resposta, timeout = gerar(prompt)
    return resposta.strip().upper().startswith("SIM"), timeout


def _completar(gerar, texto, contexto):
    """Continua o parágrafo depois do fim da frase-âncora, com 1 a 4 frases (sorteado), e corta no fim da última.
    Devolve "" se a LLM não continuar direito."""
    n = _sorteio.randint(*FRASES_DEPOIS)
    prompt = (f"{contexto}\n\nEscreva este parágrafo em português brasileiro, em texto corrido, sem títulos, listas ou "
              f"marcações. Depois do texto que já está escrito, acrescente mais {n} frase{'s' if n > 1 else ''} e "
              f"termine o parágrafo.")
    timeout = False
    palavras = texto.split()
    for _ in range(TENTATIVAS_CONTINUACAO):
        resposta, t = gerar(prompt, prefill=texto)
        timeout = timeout or t
        cont = normalizar_paragrafo(primeiro_paragrafo(resposta))
        if cont.lower().startswith(texto.lower()):  # Eco do texto dado
            cont = cont[len(texto):].lstrip()
        if not tem_texto(cont) or repete_inicio(cont, palavras):
            continue
        ws = cont.split()
        fins = _fins_de_frase(ws)[1:]
        if len(fins) >= n:  # A LLM escreveu mais frases que o sorteado: fica com as n primeiras
            ws = ws[:fins[n - 1]]
        return " ".join(ws), timeout
    return "", timeout


# ====
# Encaixe
# ====
def _partidas(fins, b, k):
    """Para a frase-âncora depois da palavra b do começo: {j: a}, em que o parágrafo começa na palavra a+1 do
    começo e a palavra secreta precisa ser a j-ésima da frase-âncora (b - a + j = k)."""
    return {k - (b - a): a for a in fins if a <= b and b - a <= k - 1}


def _ancoras(fins, k):
    """Pontos b (fins de frase) em que a frase-âncora pode entrar, dos que dão mais posições j confortáveis
    (2 a 12) para os que dão menos. Com empate, prefere o b maior (mais texto antes da frase-âncora)."""
    def nota(b):
        js = _partidas(fins, b, k)
        return (sum(1 for j in js if 2 <= j <= 12), len(js), b)
    return sorted((b for b in fins if _partidas(fins, b, k)), key=nota, reverse=True)


def _j_de_referencia(js):
    """A posição pedida à LLM como referência: a mais perto de J_CONFORTAVEL, evitando a 1ª palavra da frase."""
    return min(js, key=lambda j: (j == 1, abs(j - J_CONFORTAVEL)))


def _sugestoes(js, pedidos):
    """As posições sugeridas em cada um dos `pedidos` do mesmo ponto. Com VARIAR_POSICAO_SUGERIDA, cada pedido
    recebe POSICOES_POR_PEDIDO posições que servem, diferentes entre os pedidos sempre que houver posições bastantes;
    as mais perto de J_CONFORTAVEL vêm primeiro e a 1ª palavra da frase fica por último."""
    if not VARIAR_POSICAO_SUGERIDA:
        return [[_j_de_referencia(js)]] * pedidos
    ordem = sorted(js, key=lambda j: (j == 1, j > 15, abs(j - J_CONFORTAVEL)))
    boas = [j for j in ordem if 2 <= j <= 15]
    ordem = boas or ordem  # Só sugere a 1ª palavra ou posições depois da 15ª quando não há outra que sirva
    grupos = []
    for i in range(pedidos):
        inicio = (i * POSICOES_POR_PEDIDO) % len(ordem)
        grupo = (ordem[inicio:] + ordem[:inicio])[:POSICOES_POR_PEDIDO]
        grupos.append(sorted(grupo))
    return grupos


def _pedir_lote(gerar, prompts):
    """Faz os pedidos ao mesmo tempo, se o gerador permitir (gerar.varios), ou um depois do outro."""
    varios = getattr(gerar, "varios", None)
    return varios(prompts) if varios else [gerar(p) for p in prompts]


def _escolher(opcoes, partidas):
    """As opções que encaixam, em ordem de preferência: primeiro, sorteadas, as que têm a palavra no meio ou no
    começo da frase; depois as que têm a palavra no fim, cada uma mantida só com probabilidade
    ACEITAR_PALAVRA_NO_FIM (para a palavra secreta não fechar a frase mais vezes que uma palavra qualquer)."""
    encaixes = [(frase, j) for frase, j in opcoes if j in partidas]
    _sorteio.shuffle(encaixes)
    meio = [(f, j) for f, j in encaixes if j < len(f)]
    fim = [(f, j) for f, j in encaixes if j == len(f) and _sorteio.random() < ACEITAR_PALAVRA_NO_FIM]
    return meio + fim


def _montar(gerar, fixo, frase, contexto):
    texto = " ".join(list(fixo) + list(frase))
    cont, timeout = _completar(gerar, texto, contexto)
    return (f"{texto} {cont}" if cont else texto), timeout


# ====
# Palavras com maiúscula: a palavra abre a frase-âncora
# ====
def _abre_a_frase(frase, j):
    """A palavra secreta (a j-ésima da frase) está na abertura: é a 1ª palavra, sem vírgula logo depois, ou a 2ª,
    depois de um artigo ou contração."""
    if FIM_DE_FRASE.search(frase[j - 1]) or frase[j - 1].endswith((",", ";", ":")):
        return False
    return j == 1 or (j == 2 and limpar(frase[0]) in ABERTURAS)


def _ancora_no_inicio(gerar, palavra, partidas, fixo, contexto):
    """Opções da próxima frase com a palavra na abertura. `partidas` é {j: a} com as posições j (1 ou 2) que
    encaixam. Devolve (frase, j, timeout); frase é None se nenhuma servir."""
    timeout = False
    for _ in range(PEDIDOS_DE_OPCOES):
        resposta, t = gerar(_prompt_frases_no_inicio(palavra, set(partidas), fixo, contexto))
        timeout = timeout or t
        opcoes = [(frase, j) for frase, j in _ler_frases(resposta, palavra) if j in partidas and _abre_a_frase(frase, j)]
        _sorteio.shuffle(opcoes)
        for frase, j in opcoes[:FILTROS_POR_PEDIDO]:
            ok, t = _frase_aceitavel(gerar, frase, palavra)
            timeout = timeout or t
            if ok:
                return frase, j, timeout
    return None, None, timeout


def _tamanhos_da_ponte(precisa, pedido):
    """Os tamanhos de ponte sugeridos no pedido número `pedido`: 3 dos que servem, os mais perto de 12 palavras
    primeiro, girando entre os pedidos."""
    ordem = sorted(precisa, key=lambda n: abs(n - 12))
    inicio = (pedido * POSICOES_POR_PEDIDO) % len(ordem)
    return sorted((ordem[inicio:] + ordem[:inicio])[:POSICOES_POR_PEDIDO])


def _paragrafo_com_maiuscula(gerar, palavra, k, contexto):
    """A palavra abre a frase-âncora (j = 1, ou j = 2 depois de um artigo ou contração). Devolve (parágrafo, timeout);
    parágrafo é None se nada encaixar.

    1. Encaixe direto: o começo tem um ponto de partida a e um fim de frase b com b - a = k - j. O parágrafo começa
       na palavra a+1 do começo, e a frase-âncora vem depois de b.
    2. Frase-ponte: se não houver, a LLM escreve opções da frase seguinte ao começo (sem a palavra), e o programa
       escolhe uma com o tamanho que falta (k - j - (b - a) palavras). A frase-âncora vem depois da ponte.
    """
    timeout = False
    for _ in range(TENTATIVAS_INICIO):
        inicio, t = _pedir_inicio(gerar, palavra, k, contexto)
        timeout = timeout or t
        if not inicio or _ocorrencias(inicio, palavra):
            continue
        fins = _fins_de_frase(inicio)
        diretos = {b: {j: b - (k - j) for j in (1, 2) if b - (k - j) in fins} for b in fins}
        for b in sorted((b for b in diretos if diretos[b]), reverse=True)[:ANCORAS_POR_INICIO]:
            frase, j, t = _ancora_no_inicio(gerar, palavra, diretos[b], inicio[:b], contexto)
            timeout = timeout or t
            if frase:
                MODOS.append("maiuscula")
                paragrafo, t = _montar(gerar, inicio[diretos[b][j]:b], frase, contexto)
                return paragrafo, timeout or t
        # Pontos b para a ponte: {tamanho da ponte: {j: a}}. Os que aceitam mais tamanhos confortáveis (8 a 16
        # palavras) vêm primeiro. Com b = 0, a ponte é a primeira frase do parágrafo.
        pontos = {}
        for b in fins:
            precisa = {}
            for a in fins:
                for j in (1, 2):
                    n = k - j - (b - a)
                    if a <= b and PONTE_MIN <= n <= PONTE_MAX:
                        precisa.setdefault(n, {})[j] = a
            if precisa:
                pontos[b] = precisa
        ordem = sorted(pontos, key=lambda b: (sum(1 for n in pontos[b] if 8 <= n <= 16), b), reverse=True)
        for b in ordem[:ANCORAS_POR_INICIO]:
            precisa = pontos[b]
            for pedido in range(PEDIDOS_DE_OPCOES):
                resposta, t = gerar(_prompt_ponte(palavra, _tamanhos_da_ponte(precisa, pedido), inicio[:b], contexto))
                timeout = timeout or t
                pontes = [_fechar_frase(ws) for ws in _ler_opcoes(resposta, PONTE_MIN)
                          if len(ws) in precisa and not _ocorrencias(ws, palavra)]
                if not pontes:
                    continue
                ponte = _sorteio.choice(pontes)
                partidas = precisa[len(ponte)]
                frase, j, t = _ancora_no_inicio(gerar, palavra, partidas, inicio[:b] + ponte, contexto)
                timeout = timeout or t
                if frase:
                    MODOS.append("maiuscula_ponte")
                    paragrafo, t = _montar(gerar, inicio[partidas[j]:b] + ponte, frase, contexto)
                    return paragrafo, timeout or t
                break  # Nenhuma frase-âncora depois desta ponte: tenta o próximo ponto
    return None, timeout


def gerar_paragrafo(gerar, palavra, k, contexto, feedback):
    """Devolve (parágrafo, tempo_limite_estourado). `gerar(prompt, prefill=None)` chama a LLM.

    Recursos, em ordem: (0) para palavras com maiúscula, a palavra abrindo a frase-âncora (desligado por padrão);
    (1) opções de frase escritas livremente; (2) frase em lista numerada aprovada pelo filtro (desligado por padrão);
    (3) o P3 v2. `MODOS` registra qual deles resolveu o parágrafo.
    """
    timeout = False
    if MAIUSCULA_NO_INICIO_DA_FRASE and _tem_maiuscula(palavra):
        paragrafo, timeout = _paragrafo_com_maiuscula(gerar, palavra, k, contexto)
        if paragrafo:
            return paragrafo, timeout
    if PALAVRA_EM_MINUSCULAS:
        # A LLM recebe a palavra em minúsculas e a usa onde fizer sentido. Se ela abrir uma frase, _fechar_frase põe
        # a maiúscula (e o P3 v2, no último recurso, faz o mesmo).
        palavra = palavra.lower()
    tentados = []  # (começo, b, {j: a}) já tentados, reaproveitados no segundo recurso
    for _ in range(TENTATIVAS_INICIO):
        inicio, t = _pedir_inicio(gerar, palavra, k, contexto)
        timeout = timeout or t
        if _ocorrencias(inicio, palavra):
            continue  # A palavra já está no começo e seria a primeira ocorrência, fora da posição k
        fins = _fins_de_frase(inicio)
        # Os pedidos de opções de todos os pontos deste começo, na ordem de preferência. Eles vão em lotes do tamanho
        # de gerar.paralelo; com 1, é o mesmo que fazer um depois do outro e parar no primeiro que encaixar.
        tarefas = []
        for b in _ancoras(fins, k)[:ANCORAS_POR_INICIO]:
            partidas = _partidas(fins, b, k)
            tentados.append((inicio, b, partidas))
            for js in _sugestoes(partidas, PEDIDOS_DE_OPCOES):
                tarefas.append((b, partidas, _prompt_frases(palavra, js, inicio[:b], contexto)))
        tamanho_lote = max(1, getattr(gerar, "paralelo", 1))
        for i in range(0, len(tarefas), tamanho_lote):
            lote = tarefas[i:i + tamanho_lote]
            respostas = _pedir_lote(gerar, [prompt for _, _, prompt in lote])
            for (b, partidas, _), (resposta, t) in zip(lote, respostas):
                timeout = timeout or t
                for frase, j in _escolher(_ler_frases(resposta, palavra), partidas)[:FILTROS_POR_PEDIDO]:
                    ok, t = _frase_aceitavel(gerar, frase, palavra)
                    timeout = timeout or t
                    if ok:
                        MODOS.append("opcoes")
                        paragrafo, t = _montar(gerar, inicio[partidas[j]:b], frase, contexto)
                        return paragrafo, timeout or t
    for inicio, b, partidas in tentados[:ANCORAS_POR_INICIO]:
        j = _j_de_referencia(partidas)
        for _ in range(TENTATIVAS_NUMERADA):
            frase, t = _frase_numerada(gerar, palavra, j, inicio[:b], contexto)
            timeout = timeout or t
            if not frase:
                continue
            ok, t = _frase_aceitavel(gerar, frase, palavra)
            timeout = timeout or t
            if ok:
                MODOS.append("lista")
                paragrafo, t = _montar(gerar, inicio[partidas[j]:b], frase, contexto)
                return paragrafo, timeout or t
    MODOS.append("v2")
    paragrafo, t = v2.gerar_paragrafo(gerar, palavra, k, contexto, feedback)
    return paragrafo, timeout or t
