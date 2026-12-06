import json
import os
import re
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]  # raiz do repositório
sys.path.insert(0, str(RAIZ))  # pacote estegano
sys.path.insert(0, str(RAIZ / "experimentos" / "benchmark"))  # benchmark_modelos

from benchmark_modelos import (CANDIDATOS, MAX_RETRIES, TIMEOUT_SEGUNDOS, anexar_jsonl, erro_medio_posicao, id_execucao, ler_jsonl, limpar, ultimos_por_id)

ORIGEM = "experimento_chave"
PASTA_EXPERIMENTO = os.path.join("experimento_chave", "saidas")
PASTA_BENCHMARK = "saidas_benchmark"


def converter(r):
    candidato = next(c for c in CANDIDATOS if c["modelo"] == r["modelo"])
    grupo = "B" if candidato["raciocinio"] else "A"
    stats = r["estatisticas"]
    paragrafos = [p for p in r["texto"].split("\n\n") if p.strip()]
    for s, paragrafo in zip(stats, paragrafos):
        # O experimento não registrava as ocorrências da palavra no parágrafo
        s.setdefault("ocorrencias", sum(1 for w in paragrafo.split() if limpar(w) == s["palavra"].lower()))
    n = r["n_palavras"]
    return {
        "id": id_execucao(r["modelo"], grupo, r["estrategia"], r["genero"], r["mensagem_id"], r["repeticao"]),
        "fase": "benchmark",
        "estrategia": r["estrategia"],
        "origem": ORIGEM,
        "id_origem": r["id"],
        "data": r["data"],
        "modelo": r["modelo"],
        "familia": candidato["familia"],
        "grupo": grupo,
        "raciocinio": "desligado" if candidato["raciocinio"] else "sem suporte",
        "tipo": r["tipo"],
        "genero": r["genero"],
        "mensagem_id": r["mensagem_id"],
        "mensagem": r["mensagem"],
        "tema": r["tema"],
        "repeticao": r["repeticao"],
        "n_palavras": n,
        "timeout_s": TIMEOUT_SEGUNDOS,
        "max_retries": MAX_RETRIES,
        "erro": r["erro"],
        "palavras_inseridas": sum(s["sucesso"] for s in stats),
        "taxa_insercao": sum(s["sucesso"] for s in stats) / n,
        "decodificacao_correta": r["decodificacao_correta"],
        "taxa_palavras_decodificadas": r["taxa_palavras_decodificadas"],
        "mensagem_decodificada": r["mensagem_decodificada"],
        "total_tentativas": sum(s["tentativas"] for s in stats),
        "media_tentativas_palavra": r["media_tentativas_palavra"],
        "timeouts": r["timeouts"],
        "palavras_repetidas": sum(1 for s in stats if s["ocorrencias"] > 1),
        "n_paragrafos": len(paragrafos),
        "paragrafos_desalinhados": len(paragrafos) != n,
        "tempo_total_s": r["tempo_total_s"],
        "tempo_medio_palavra_s": r["tempo_medio_palavra_s"],
        "media_palavras_paragrafo": r["media_palavras_paragrafo"],
        "erro_medio_posicao": erro_medio_posicao(stats),
        "texto": r["texto"],
        "token": None,
        "estatisticas": stats,
    }


def main():
    execucoes = [r for r in ultimos_por_id(ler_jsonl(os.path.join(PASTA_EXPERIMENTO, "execucoes.jsonl"))) if r["estrategia"] in ("P1", "P2") and not r["erro"]]
    julgamentos = {j["id"]: j for j in ultimos_por_id(ler_jsonl(os.path.join(PASTA_EXPERIMENTO, "julgamentos.jsonl")))}

    arq_exec = os.path.join(PASTA_BENCHMARK, "execucoes.jsonl")
    arq_julg = os.path.join(PASTA_BENCHMARK, "julgamentos.jsonl")
    ja_no_benchmark = {r["id"] for r in ler_jsonl(arq_exec) if not r["erro"]}
    julgados = {j["id"] for j in ler_jsonl(arq_julg)}

    importadas = notas = 0
    for r in execucoes:
        novo = converter(r)
        if novo["id"] in ja_no_benchmark:
            continue
        anexar_jsonl(arq_exec, novo)
        importadas += 1
        j = julgamentos.get(r["id"])
        if j and not j.get("erro") and novo["id"] not in julgados:
            anexar_jsonl(arq_julg, {**j, "id": novo["id"], "id_origem": r["id"], "origem": ORIGEM})
            notas += 1
    print(f"{len(execucoes)} execuções de P1/P2 no experimento; {importadas} importadas e {notas} notas do juiz copiadas.")


if __name__ == "__main__":
    main()
