"""
Mede o tempo do P4 por etapa e o efeito das acelerações de 2026-12-03:
- começo com frases curtas (INICIO_COM_FRASES_CURTAS);
- posições sugeridas variadas (VARIAR_POSICAO_SUGERIDA);
- pedidos de opções ao mesmo tempo (paralelo; o Ollama precisa de OLLAMA_NUM_PARALLEL >= paralelo para ganhar tempo).

Configurações medidas (por modelo), com as mensagens M1 a M3 do benchmark:
- P3: o P3 do benchmark, como referência;
- P4 antes: sem as acelerações, um pedido por vez;
- P4 sem paralelo: com as duas mudanças de prompt, um pedido por vez;
- P4 completo: com as duas mudanças e 2 pedidos ao mesmo tempo (o padrão era 2 na medição; depois dela, passou a ser 1).

Rode da raiz do repositório do TCC:
    python nova_organizacao/experimentos/teste_p3v2/medir_tempo_p4.py --modelos gemma3:4b gemma2:9b
A saída vai para teste_p3v2/medir_tempo_p4.jsonl (uma linha por configuração) e para a tela.
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from estegano import EsteganografiaComSenha, decodificar, posicao_maxima  # noqa: E402
from estegano.comum.texto import limpar  # noqa: E402
from estegano.p4_frase_ancora import estrategia as p4  # noqa: E402

CASOS = [("reunião amanhã cedo na biblioteca", "Vida universitária", "senha-tcc-M1", "Narrativo", "Conto"),
         ("chave escondida embaixo do vaso azul", "Jardinagem", "senha-tcc-M2", "Dissertativo", "Artigo de opinião"),
         ("projeto aprovado parabéns equipe", "Tecnologia", "senha-tcc-M3", "Narrativo", "Conto")]
CONFIGURACOES = {
    "P3": {"estrategia": "P3", "curtas": False, "variar": False, "paralelo": 1},
    "P4 antes": {"estrategia": "P4", "curtas": False, "variar": False, "paralelo": 1},
    "P4 sem paralelo": {"estrategia": "P4", "curtas": True, "variar": True, "paralelo": 1},
    "P4 completo": {"estrategia": "P4", "curtas": True, "variar": True, "paralelo": 2},
}


def etapa(prompt):
    if "Responda apenas SIM ou" in prompt:
        return "filtro"
    if "opções diferentes" in prompt:
        return "opções"
    if "acrescente mais" in prompt:
        return "continuação"
    if "começo deste parágrafo" in prompt:
        return "começo"
    return "outros"


def medir(modelo, nome, cfg):
    p4.INICIO_COM_FRASES_CURTAS = cfg["curtas"]
    p4.VARIAR_POSICAO_SUGERIDA = cfg["variar"]
    chamadas, tempos = defaultdict(int), defaultdict(float)
    total, paragrafos, certos = 0.0, 0, 0
    modos = defaultdict(int)
    for msg, tema, senha, tipo, genero in CASOS:
        est = EsteganografiaComSenha(modelo, cfg["estrategia"], 5, 60, paralelo=cfg["paralelo"])
        original = est._gerar

        def cronometrado(prompt, prefill=None, _orig=original):
            t = time.time()
            r = _orig(prompt, prefill)
            chamadas[etapa(prompt)] += 1
            tempos[etapa(prompt)] += time.time() - t
            return r

        est._gerar = cronometrado
        p4.MODOS.clear()
        t0 = time.time()
        texto = est.codificar(msg, senha, tema, tipo, genero)
        total += time.time() - t0
        for m in p4.MODOS:
            modos[m] += 1
        paragrafos += len(msg.split())
        decod = decodificar(texto, senha, posicao_maxima(cfg["estrategia"]))
        certos += [limpar(w) for w in decod.split()] == [limpar(w) for w in msg.split()]
    return {"modelo": modelo, "configuracao": nome, **cfg, "paragrafos": paragrafos,
            "textos_decodificados": f"{certos}/{len(CASOS)}", "tempo_total_s": round(total, 1),
            "s_por_paragrafo": round(total / paragrafos, 1),
            "chamadas_por_paragrafo": round(sum(chamadas.values()) / paragrafos, 1),
            "chamadas": dict(chamadas), "tempo_por_etapa_s": {k: round(v, 1) for k, v in tempos.items()},
            "modos": dict(modos)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelos", nargs="+", default=["gemma3:4b"])
    ap.add_argument("--configuracoes", nargs="+", default=list(CONFIGURACOES), choices=list(CONFIGURACOES))
    ap.add_argument("--saida", default="teste_p3v2/medir_tempo_p4.jsonl")
    args = ap.parse_args()
    for modelo in args.modelos:
        for nome in args.configuracoes:
            r = medir(modelo, nome, CONFIGURACOES[nome])
            with open(args.saida, "a", encoding="utf-8") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"{modelo} | {nome:<16} | {r['s_por_paragrafo']:5.1f} s/parágrafo | "
                  f"{r['chamadas_por_paragrafo']:4.1f} chamadas/parágrafo | decod. {r['textos_decodificados']} | "
                  f"opções {r['chamadas'].get('opções', 0)} | modos {r['modos']}", flush=True)


if __name__ == "__main__":
    main()
