"""
Compara o P3 do benchmark, o P3 v2 e o P4 nos textos de teste (execucoes.jsonl de gerar_textos_teste.py).

Medidas, por estratégia:
- textos decodificados e tempo por texto;
- onde a palavra escondida fica na frase: abrindo a frase (posição 1), no meio ou fechando a frase. Se a palavra
  abre a frase com frequência, isso vira um padrão que ajuda a encontrá-la;
- tamanho médio da frase que contém a palavra;
- onde a palavra fica no parágrafo (posição k dividida pelo número de palavras do parágrafo);
- no P4, qual recurso resolveu cada parágrafo (opcoes, lista ou v2).

Rode da raiz do repositório do TCC:
    python nova_organizacao/experimentos/teste_p3v2/analise_versoes.py [--execucoes teste_p3v2/execucoes.jsonl]
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from estegano import posicoes_da_senha  # noqa: E402

FIM = re.compile(r"[.!?][\"'”’»)]*$")
ESTRATEGIAS = ["P3", "P3v2", "P4"]


def frase_da_posicao(palavras, k):
    """Devolve (posição da palavra na frase, tamanho da frase, é a última palavra da frase)."""
    ini = k - 1
    while ini > 0 and not FIM.search(palavras[ini - 1]):
        ini -= 1
    fim = k - 1
    while fim < len(palavras) - 1 and not FIM.search(palavras[fim]):
        fim += 1
    return k - ini, fim - ini + 1, fim == k - 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--execucoes", default="teste_p3v2/execucoes.jsonl")
    args = ap.parse_args()
    with open(args.execucoes, encoding="utf-8") as f:
        registros = [json.loads(linha) for linha in f if linha.strip()]

    print(f"{'Medida':<42}" + "".join(f"{e:>10}" for e in ESTRATEGIAS))
    linhas = {}
    for est in ESTRATEGIAS:
        rs = [r for r in registros if r["estrategia"] == est and not r.get("erro")]
        abre = meio = fecha = n = 0
        tamanhos = []
        relativas = []
        modos = Counter()
        for r in rs:
            modos.update(r.get("modos", []))
            senha = f"senha-tcc-{r['mensagem_id']}"
            # Registros sem "posicao_maxima" (P3 do benchmark, P3 v2 e a 1ª rodada do P4, quando ele se chamava P3v3) usam a faixa padrão
            posicoes = posicoes_da_senha(senha, len(r["mensagem"].split()), r.get("posicao_maxima", 20))
            for paragrafo, k in zip(r["texto"].split("\n\n"), posicoes):
                ws = paragrafo.split()
                if k > len(ws):
                    continue
                j, tamanho, ultima = frase_da_posicao(ws, k)
                n += 1
                tamanhos.append(tamanho)
                relativas.append(k / len(ws))
                if j == 1:
                    abre += 1
                elif ultima:
                    fecha += 1
                else:
                    meio += 1
        ok = sum(1 for r in rs if r.get("decodificacao_correta"))
        tempos = [r["tempo_total_s"] for r in rs if r.get("tempo_total_s")]
        total_modos = sum(modos.values())
        linhas[est] = {
            "Textos decodificados": f"{ok}/{len(rs)}",
            "Tempo médio por texto (s)": f"{sum(tempos) / len(tempos):.0f}" if tempos else "-",
            "Palavras analisadas": str(n),
            "Palavra abre a frase": f"{100 * abre / n:.0f}%" if n else "-",
            "Palavra no meio da frase": f"{100 * meio / n:.0f}%" if n else "-",
            "Palavra fecha a frase": f"{100 * fecha / n:.0f}%" if n else "-",
            "Posição no parágrafo (média, % do tamanho)": f"{100 * sum(relativas) / len(relativas):.0f}%" if relativas else "-",
            "Posição no parágrafo (máxima)": f"{100 * max(relativas):.0f}%" if relativas else "-",
            "Palavra na 2ª metade do parágrafo": f"{100 * sum(x > 0.5 for x in relativas) / len(relativas):.0f}%" if relativas else "-",
            "Palavras na frase da palavra (média)": f"{sum(tamanhos) / len(tamanhos):.1f}" if tamanhos else "-",
            "Recurso: opções livres": f"{100 * modos['opcoes'] / total_modos:.0f}%" if total_modos else "-",
            "Recurso: lista numerada": f"{100 * modos['lista'] / total_modos:.0f}%" if total_modos else "-",
            "Recurso: P3 v2 (último recurso)": f"{100 * modos['v2'] / total_modos:.0f}%" if total_modos else "-",
        }
    for medida in next(iter(linhas.values())):
        print(f"{medida:<42}" + "".join(f"{linhas[e][medida]:>10}" for e in ESTRATEGIAS))
    print("\nRecursos: contagem por chamada de gerar_paragrafo (inclui as tentativas repetidas pelo laço comum).")


if __name__ == "__main__":
    main()
