"""
Teste do servidor de LLM (um Ollama acessado pela rede): modelos, velocidade e um texto do P4 por modelo.

Para cada modelo:
1. velocidade: o mesmo pedido curto duas vezes (a 1ª carrega o modelo na memória), com as durações que o próprio
   Ollama devolve: tempo de carga, tokens por segundo na geração e tempo total visto daqui (inclui a rede);
2. P4: um texto da mensagem M1 (Conto), como em medir_tempo_p4.py, com o tempo e as chamadas por parágrafo e a
   decodificação.
No fim, 2 pedidos ao mesmo tempo com o primeiro modelo, para ver se o servidor os processa juntos ou em fila.

Rode da raiz do repositório:
    python experimentos/servidor_llm/testar_servidor.py              # os 4 modelos do TCC
    python experimentos/servidor_llm/testar_servidor.py --baixar     # baixa os que faltam
A saída vai para teste_servidor_llm/resultado.jsonl (uma linha por medida) e para a tela.
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ollama import Client

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from estegano import AJUDA_LLM, EsteganografiaComSenha, decodificar, descricao_llm, ler_llm, posicao_maxima  # noqa: E402
from estegano.comum.texto import limpar  # noqa: E402
from estegano.p4_frase_ancora import estrategia as p4  # noqa: E402

# Modelos do TCC: 2 já estavam no servidor e 2 nós baixamos para o teste
MODELOS = ["gemma3:4b", "ministral-3:8b", "gemma2:9b", "granite4.1:8b"]
PROMPT = ("Escreva um parágrafo de cerca de 100 palavras, em português brasileiro, sobre a vida universitária. "
          "Responda apenas com o texto.")
CASO = ("reunião amanhã cedo na biblioteca", "Vida universitária", "senha-tcc-M1", "Narrativo", "Conto")
REFERENCIA_LOCAL = {"gemma3:4b": 16.0, "gemma2:9b": 47.5}  # s/parágrafo no P4 na nossa RTX 4050 (medir_tempo_p4.py)


def s(ns):
    return round((ns or 0) / 1e9, 2)


def think_do_modelo(cliente, modelo):
    """Desliga o raciocínio nos modelos que o têm, o mesmo critério de benchmark_modelos.py."""
    try:
        return False if "thinking" in list(cliente.show(modelo).capabilities or []) else None
    except Exception:
        return None


def baixar(cliente, modelo):
    print(f"Baixando {modelo} no servidor...", flush=True)
    ultimo = -1
    for parte in cliente.pull(modelo, stream=True):
        if parte.total and parte.completed:
            pct = int(100 * parte.completed / parte.total) // 10 * 10
            if pct != ultimo:
                print(f"  {parte.status}: {pct}%", flush=True)
                ultimo = pct
    print(f"  {modelo}: pronto", flush=True)


def velocidade(cliente, modelo, think):
    medidas = []
    for chamada in (1, 2):
        t0 = time.time()
        kwargs = {"think": think} if think is not None else {}
        r = cliente.generate(model=modelo, prompt=PROMPT, stream=False,
                             options={"temperature": 0.9, "num_ctx": 2048, "num_predict": 150}, **kwargs)
        total = time.time() - t0
        medidas.append({"chamada": chamada, "tempo_total_s": round(total, 2), "carga_s": s(r.load_duration),
                        "tokens_gerados": r.eval_count, "geracao_s": s(r.eval_duration),
                        "tokens_por_s": round(r.eval_count / s(r.eval_duration), 1) if r.eval_duration else None,
                        "prompt_s": s(r.prompt_eval_duration),
                        "rede_e_fila_s": round(total - s(r.total_duration), 2)})
    return medidas


def texto_p4(host, modelo, think):
    msg, tema, senha, tipo, genero = CASO
    est = EsteganografiaComSenha(modelo, "P4", 5, 60, think=think, host=host)
    chamadas = defaultdict(int)
    original = est._gerar

    def contado(prompt, prefill=None):
        chamadas["total"] += 1
        return original(prompt, prefill)

    est._gerar = contado
    p4.MODOS.clear()
    t0 = time.time()
    texto = est.codificar(msg, senha, tema, tipo, genero)
    total = time.time() - t0
    decod = decodificar(texto, senha, posicao_maxima("P4"))
    n = len(msg.split())
    return {"paragrafos": n, "tempo_total_s": round(total, 1), "s_por_paragrafo": round(total / n, 1),
            "chamadas_por_paragrafo": round(chamadas["total"] / n, 1), "modos": list(p4.MODOS),
            "decodificacao_correta": [limpar(w) for w in decod.split()] == [limpar(w) for w in msg.split()],
            "referencia_local_s_por_paragrafo": REFERENCIA_LOCAL.get(modelo), "texto": texto}


def simultaneos(cliente, modelo):
    def um(_):
        t0 = time.time()
        cliente.generate(model=modelo, prompt=PROMPT, stream=False,
                         options={"temperature": 0.9, "num_ctx": 2048, "num_predict": 150})
        return time.time() - t0
    sozinho = um(0)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=2) as ex:
        cada = list(ex.map(um, range(2)))
    juntos = time.time() - t0
    # Em fila, os 2 levam cerca de 2x o tempo de 1; processados juntos, perto de 1x
    return {"um_pedido_s": round(sozinho, 2), "dois_juntos_total_s": round(juntos, 2),
            "dois_juntos_cada_s": [round(c, 2) for c in cada], "razao": round(juntos / sozinho, 2)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llm", nargs="+", metavar="LLM", default=["servidor"],
                    help=AJUDA_LLM + ". Padrão: servidor, com a URL perguntada no terminal")
    ap.add_argument("--modelos", nargs="+", default=MODELOS)
    ap.add_argument("--baixar", action="store_true", help="baixa no servidor os modelos que faltam")
    ap.add_argument("--sem-p4", action="store_true", help="só a velocidade, sem o texto do P4")
    ap.add_argument("--saida", default="teste_servidor_llm/resultado.jsonl")
    args = ap.parse_args()
    host = ler_llm(args.llm)
    cliente = Client(host=host, timeout=600)
    Path(args.saida).parent.mkdir(parents=True, exist_ok=True)

    def gravar(registro):
        registro = {"data": time.strftime("%Y-%m-%dT%H:%M:%S"), "llm": host or "local", **registro}
        with open(args.saida, "a", encoding="utf-8") as f:
            f.write(json.dumps(registro, ensure_ascii=False) + "\n")

    versao = cliente._client.get("/api/version").json().get("version")
    existentes = [m.model for m in cliente.list().models]
    print(f"{descricao_llm(host)}: Ollama {versao}, {len(existentes)} modelos: {', '.join(existentes)}", flush=True)
    gravar({"medida": "modelos", "versao": versao, "modelos": existentes})

    modelos = []
    for modelo in args.modelos:
        if modelo not in existentes:
            if not args.baixar:
                print(f"{modelo}: não está no servidor (use --baixar)", flush=True)
                continue
            try:
                baixar(cliente, modelo)
            except Exception as e:
                print(f"{modelo}: o servidor recusou o download ({type(e).__name__}: {e})", flush=True)
                gravar({"medida": "download", "modelo": modelo, "erro": f"{type(e).__name__}: {e}"})
                continue
        modelos.append(modelo)

    for modelo in modelos:
        think = think_do_modelo(cliente, modelo)
        v = velocidade(cliente, modelo, think)
        gravar({"medida": "velocidade", "modelo": modelo, "think": think, "chamadas": v})
        print(f"{modelo}: carga {v[0]['carga_s']} s | {v[1]['tokens_por_s']} tokens/s | "
              f"pedido de 150 tokens: {v[0]['tempo_total_s']} s (1ª) e {v[1]['tempo_total_s']} s (2ª) | "
              f"rede e fila {v[1]['rede_e_fila_s']} s", flush=True)
        if not args.sem_p4:
            r = texto_p4(host, modelo, think)
            gravar({"medida": "p4", "modelo": modelo, **r})
            ref = f" (local: {r['referencia_local_s_por_paragrafo']} s)" if r["referencia_local_s_por_paragrafo"] else ""
            print(f"{modelo}: P4 {r['s_por_paragrafo']} s/parágrafo{ref} | {r['chamadas_por_paragrafo']} "
                  f"chamadas/parágrafo | decodificação {'certa' if r['decodificacao_correta'] else 'ERRADA'} | "
                  f"modos {r['modos']}", flush=True)

    if modelos:
        r = simultaneos(cliente, modelos[0])
        gravar({"medida": "simultaneos", "modelo": modelos[0], **r})
        print(f"{modelos[0]}: 1 pedido {r['um_pedido_s']} s; 2 ao mesmo tempo {r['dois_juntos_total_s']} s "
              f"(razão {r['razao']}: perto de 1 = juntos, perto de 2 = em fila)", flush=True)


if __name__ == "__main__":
    main()
