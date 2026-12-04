"""
Textos de teste do P3 v2 e do P4, para leitura dos autores antes de rodar o benchmark.

Gera, para cada modelo × gênero × mensagem, um texto com cada estratégia nova (P3 v2 e P4) e os coloca ao lado
do texto do P3 do benchmark com o mesmo modelo, gênero, mensagem e senha (repetição 1). As senhas são as do benchmark ("senha-tcc-M1" etc.),
então as posições das palavras são as mesmas nos dois textos. A mensagem M4 tem palavras com inicial maiúscula,
para testar o caso em que a palavra abre uma frase; ela não existe no benchmark.

Saídas (na pasta --saida):
- textos_teste.md: os pares de textos, com as palavras escondidas marcadas;
- execucoes.jsonl: os registros no formato do benchmark (P3v2, P4 e os P3 pareados; no P4, o campo "modos" diz
  qual recurso resolveu cada parágrafo), para a análise das emendas:
      python repo_scripts/04_benchmark/analise_emendas_p3.py --execucoes teste_p3v2/execucoes.jsonl
             --julgamentos nenhum --saida teste_p3v2/analise_emendas.txt

Rode da raiz do repositório do TCC (onde está saidas_benchmark/):
    python nova_organizacao/experimentos/teste_p3v2/gerar_textos_teste.py
A geração é retomável: execuções já gravadas em execucoes.jsonl são puladas. Use --estrategias P4 para gerar só
uma das estratégias.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raiz de nova_organizacao (pacote estegano)
from estegano import EsteganografiaComSenha, decodificar, posicao_maxima, posicoes_da_senha  # noqa: E402
from estegano.comum.texto import limpar  # noqa: E402
from estegano.p4_frase_ancora import estrategia as p4  # noqa: E402

MODELOS = ["gemma3:4b", "gemma2:9b"]
NOVAS = ["P3v2", "P4"]
GENEROS = [("Narrativo", "Conto"), ("Dissertativo", "Artigo de opinião")]
MENSAGENS = [
    {"id": "M1", "mensagem": "reunião amanhã cedo na biblioteca", "tema": "Vida universitária"},
    {"id": "M2", "mensagem": "chave escondida embaixo do vaso azul", "tema": "Jardinagem"},
    {"id": "M3", "mensagem": "projeto aprovado parabéns equipe", "tema": "Tecnologia"},
    {"id": "M4", "mensagem": "Reunião amanhã na Biblioteca Central", "tema": "Vida universitária"},
]
MAX_TENTATIVAS = 5      # Mesmos parâmetros do benchmark
TIMEOUT_SEGUNDOS = 60


def senha_da_mensagem(msg):
    return f"senha-tcc-{msg['id']}"


def id_execucao(modelo, estrategia, genero, msg_id):
    return f"{modelo}|A|{estrategia}|{genero}|{msg_id}|1"


def ler_jsonl(caminho):
    if not Path(caminho).exists():
        return []
    with open(caminho, encoding="utf-8") as f:
        return [json.loads(linha) for linha in f if linha.strip()]


def marcar(texto, posicoes):
    """Marca a palavra escondida de cada parágrafo com **[ ]**."""
    saida = []
    for p, k in zip([p.strip() for p in texto.split("\n\n") if p.strip()], posicoes):
        ws = p.split()
        if 1 <= k <= len(ws):
            ws[k - 1] = f"**[{ws[k - 1]}]**"
        saida.append(" ".join(ws))
    return "\n\n".join(saida)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--saida", default="teste_p3v2")
    ap.add_argument("--benchmark", default="saidas_benchmark/execucoes.jsonl")
    ap.add_argument("--estrategias", nargs="+", default=NOVAS, choices=NOVAS)
    ap.add_argument("--mensagens", nargs="+", default=[m["id"] for m in MENSAGENS],
                    choices=[m["id"] for m in MENSAGENS], help="gera só estas mensagens (o relatório mostra todas)")
    args = ap.parse_args()
    pasta = Path(args.saida)
    pasta.mkdir(parents=True, exist_ok=True)
    arq = pasta / "execucoes.jsonl"

    benchmark = {r["id"]: r for r in ler_jsonl(args.benchmark)}
    registros = {r["id"]: r for r in ler_jsonl(arq)}

    # Os P3 do benchmark com as mesmas combinações entram no arquivo, para a análise comparar o mesmo recorte
    for modelo in MODELOS:
        for _, genero in GENEROS:
            for msg in MENSAGENS:
                rid = id_execucao(modelo, "P3", genero, msg["id"])
                if rid in benchmark and rid not in registros:
                    registros[rid] = benchmark[rid]
                    with open(arq, "a", encoding="utf-8") as f:
                        f.write(json.dumps(benchmark[rid], ensure_ascii=False) + "\n")

    gerar_msgs = [m for m in MENSAGENS if m["id"] in args.mensagens]
    total = len(MODELOS) * len(GENEROS) * len(gerar_msgs) * len(args.estrategias)
    n = 0
    for estrategia in args.estrategias:
        for modelo in MODELOS:
            for tipo, genero in GENEROS:
                for msg in gerar_msgs:
                    n += 1
                    rid = id_execucao(modelo, estrategia, genero, msg["id"])
                    if rid in registros:
                        continue
                    senha = senha_da_mensagem(msg)
                    print(f"[{n}/{total}] {rid}", flush=True)
                    inicio = time.time()
                    registro = {"id": rid, "fase": "benchmark", "estrategia": estrategia, "modelo": modelo,
                                "tipo": tipo, "genero": genero, "mensagem_id": msg["id"], "mensagem": msg["mensagem"],
                                "tema": msg["tema"], "repeticao": 1, "erro": None}
                    try:
                        p4.MODOS.clear()
                        est = EsteganografiaComSenha(modelo, estrategia, MAX_TENTATIVAS, TIMEOUT_SEGUNDOS)
                        texto = est.codificar(msg["mensagem"], senha, msg["tema"], tipo, genero)
                        decod = decodificar(texto, senha, posicao_maxima(estrategia))
                        registro.update({
                            "posicao_maxima": posicao_maxima(estrategia),
                            "texto": texto, "estatisticas": est.estatisticas, "mensagem_decodificada": decod,
                            "decodificacao_correta": [limpar(w) for w in decod.split()] ==
                                                     [limpar(w) for w in msg["mensagem"].split()],
                        })
                        if estrategia == "P4":
                            registro["modos"] = list(p4.MODOS)
                    except Exception as e:
                        registro["erro"] = f"{type(e).__name__}: {e}"
                    registro["tempo_total_s"] = round(time.time() - inicio, 1)
                    registros[rid] = registro
                    with open(arq, "a", encoding="utf-8") as f:
                        f.write(json.dumps(registro, ensure_ascii=False) + "\n")

    # Relatório em Markdown, com as versões lado a lado
    linhas = ["# Textos de teste do P3 v2 e do P4", "",
              "Cada caso mostra o texto do P3 do benchmark (repetição 1), o do P3 v2 e o do P4, com o mesmo modelo, "
              "gênero, mensagem e senha. A palavra escondida de cada parágrafo está marcada com **[ ]**. A mensagem M4 "
              "não existe no benchmark. No P4, \"recursos\" diz como cada parágrafo foi resolvido: opcoes (frase "
              "escrita livremente pela LLM), maiuscula (palavra com maiúscula abrindo a frase, encaixe direto), "
              "maiuscula_ponte (o mesmo, com uma frase-ponte antes), lista (frase em lista numerada aprovada pelo "
              "filtro) ou v2 (corte do P3 v2).",
              ""]
    for modelo in MODELOS:
        for tipo, genero in GENEROS:
            for msg in MENSAGENS:
                linhas += [f"## {modelo} · {genero} · {msg['id']}: \"{msg['mensagem']}\"", "",
                           f"Tema: {msg['tema']}. Senha: `{senha_da_mensagem(msg)}`.", ""]
                for nome, est_id in (("P3 (benchmark)", "P3"), ("P3 v2", "P3v2"), ("P4", "P4")):
                    r = registros.get(id_execucao(modelo, est_id, genero, msg["id"]))
                    if not r:
                        linhas += [f"### {nome}", "", "_Não há texto para esta combinação._", ""]
                        continue
                    if r.get("erro"):
                        linhas += [f"### {nome}", "", f"_Erro: {r['erro']}_", ""]
                        continue
                    ok = "correta" if r.get("decodificacao_correta") else "**errada**"
                    # Os registros sem "posicao_maxima" (P3 do benchmark e P3 v2) usam a faixa padrão, 3 a 20
                    posicoes = posicoes_da_senha(senha_da_mensagem(msg), len(msg["mensagem"].split()),
                                                 r.get("posicao_maxima", 20))
                    linhas += [f"### {nome}", "",
                               f"Posições: {posicoes}. Decodificação {ok}: \"{r.get('mensagem_decodificada', '')}\" · "
                               f"tempo {r.get('tempo_total_s', '-')} s"
                               + (f" · recursos {r['modos']}" if r.get("modos") else ""), "",
                               marcar(r["texto"], posicoes), ""]
    (pasta / "textos_teste.md").write_text("\n".join(linhas), encoding="utf-8")
    print(f"Relatório: {pasta / 'textos_teste.md'}")


if __name__ == "__main__":
    main()
