"""
Interface web do P4: um servidor que serve uma página com as abas Codificar, Histórico e Decodificar.

Rode da raiz do repositório:
    python interface/interface.py                                  # pergunta onde rodar a LLM e onde abrir a página
    python interface/interface.py --llm local --web local          # Ollama e página neste computador
    python interface/interface.py --llm servidor <URL> --web publico   # servidor de LLM e página aberta para fora

--llm: o Ollama deste computador (local) ou um servidor de LLM (servidor, seguido da URL do servidor, por exemplo
http://endereco:porta/api/generate). Se a URL faltar, o programa pergunta.
--web: só neste computador (local, 127.0.0.1:8765) ou aberta para fora (publico, 0.0.0.0:80). A página também
responde com o prefixo --prefixo, para funcionar em https://bsi.cefet-rj.br/esteganografia/.

Os resultados ficam em saidas_txt/, na pasta de onde o servidor foi iniciado.
"""
import argparse
import json
import os
import sys
import threading
import uuid
import webbrowser
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

from ollama import Client

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # raiz do repositório (pacote estegano)
from estegano import (AJUDA_LLM, TIPOS_TEXTUAIS, EsteganografiaComSenha, decodificar, descricao_llm,  # noqa: E402
                      ler_llm, perguntar_url_servidor, endereco_llm, posicao_maxima)

ESTRATEGIA = "P4"
MAX_TENTATIVAS = 5        # mesmos valores do benchmark
TIMEOUT_SEGUNDOS = 60
paralelo = 1              # pedidos simultâneos ao Ollama (--paralelo)
host_llm = None           # endereço do Ollama (--llm); None é o Ollama deste computador
prefixo = "/esteganografia"
PASTA_SAIDAS = "saidas_txt"
PAGINA = Path(__file__).with_name("pagina.html")
CAMPOS = ("modelo", "tema", "tipo", "genero", "mensagem", "senha")

tarefas = {}
trava = threading.Lock()


def modelos_do_ollama():
    try:
        return [m.get("model", m.get("name", "")) for m in Client(host=host_llm, timeout=15).list().get("models", [])]
    except Exception as e:
        print(f"Erro ao listar os modelos de {descricao_llm(host_llm)} (o Ollama está aberto?): {e}")
        return []


def think_do_modelo(modelo):
    """Desliga o raciocínio nos modelos que o têm. No benchmark, ligado, ele deixava a geração muito mais lenta sem
    melhorar o texto."""
    try:
        return False if "thinking" in list(Client(host=host_llm, timeout=15).show(modelo).capabilities or []) else None
    except Exception:
        return None


def codificar_em_segundo_plano(id_tarefa, dados):
    def progresso(i, n):
        with trava:
            tarefas[id_tarefa].update(feito=i, total=n)

    try:
        est = EsteganografiaComSenha(dados["modelo"], ESTRATEGIA, max_tentativas=MAX_TENTATIVAS,
                                     timeout_seconds=TIMEOUT_SEGUNDOS, think=think_do_modelo(dados["modelo"]),
                                     paralelo=paralelo, host=host_llm)
        texto = est.codificar(dados["mensagem"], dados["senha"], dados["tema"], dados["tipo"], dados["genero"],
                              progresso=progresso)
        na_posicao = sum(e["sucesso"] for e in est.estatisticas)
        os.makedirs(PASTA_SAIDAS, exist_ok=True)
        nome = f"saida_{ESTRATEGIA.lower()}_{dados['modelo'].replace(':', '_')}_{uuid.uuid4().hex[:6]}.json"
        saida = {
            "modelo": dados["modelo"],
            "estrategia": ESTRATEGIA,
            "mensagem_original": dados["mensagem"],
            "senha": dados["senha"],
            "tema": dados["tema"],
            "tipo_textual": dados["tipo"],
            "genero_textual": dados["genero"],
            "texto_gerado": texto,
            "palavras_na_posicao": f"{na_posicao}/{len(est.estatisticas)}",
            "posicoes": [e["posicao_alvo"] for e in est.estatisticas],
            "posicao_maxima": posicao_maxima(ESTRATEGIA),
            "data": datetime.now().isoformat(timespec="seconds"),
        }
        with open(os.path.join(PASTA_SAIDAS, nome), "w", encoding="utf-8") as f:
            json.dump(saida, f, indent=4, ensure_ascii=False)
        with trava:
            tarefas[id_tarefa].update(estado="pronto", resultado={**saida, "arquivo": nome})
    except Exception as e:
        print(f"Erro na tarefa {id_tarefa} ({descricao_llm(host_llm)}): {type(e).__name__}: {e}", flush=True)
        with trava:
            tarefas[id_tarefa].update(estado="erro", erro=f"{type(e).__name__}: {sem_endereco(str(e))} "
                                                         f"(LLM: {descricao_llm(host_llm, com_endereco=False)})")


def sem_endereco(texto):
    """Tira a URL do servidor de LLM das mensagens que vão para a página."""
    if host_llm:
        texto = texto.replace(host_llm, "[servidor de LLM]").replace(host_llm.split("://", 1)[-1], "[servidor de LLM]")
    return texto


def validar_codificacao(dados):
    faltando = [c for c in CAMPOS if not str(dados.get(c, "")).strip()]
    if faltando:
        return f"Preencha todos os campos: {', '.join(faltando)}."
    if dados["tipo"] not in TIPOS_TEXTUAIS or dados["genero"] not in TIPOS_TEXTUAIS[dados["tipo"]]["generos"]:
        return "Tipo ou gênero textual inválido."
    return None


def historico():
    if not os.path.isdir(PASTA_SAIDAS):
        return []
    itens = []
    for nome in os.listdir(PASTA_SAIDAS):
        caminho = os.path.join(PASTA_SAIDAS, nome)
        if not nome.endswith(".json"):
            continue
        try:
            with open(caminho, encoding="utf-8") as f:
                d = json.load(f)
        except Exception:
            continue
        itens.append({"arquivo": nome, "modelo": d.get("modelo", "-"), "estrategia": d.get("estrategia", "P0"),
                      "mensagem": d.get("mensagem_original", ""), "genero": d.get("genero_textual", "-"),
                      "modificado": os.path.getmtime(caminho)})
    return sorted(itens, key=lambda i: i["modificado"], reverse=True)


def ler_do_historico(nome):
    nome = os.path.basename(nome)  # não deixa ler arquivos fora de saidas_txt/
    caminho = os.path.join(PASTA_SAIDAS, nome)
    if not nome.endswith(".json") or not os.path.isfile(caminho):
        return None
    with open(caminho, encoding="utf-8") as f:
        return json.load(f)


class Rotas(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass  # sem log de cada requisição no terminal

    def _json(self, dados, status=HTTPStatus.OK):
        corpo = json.dumps(dados, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(corpo)))
        self.end_headers()
        self.wfile.write(corpo)

    def _rota(self):
        """O caminho pedido, sem o prefixo e sem a query. Devolve None se já redirecionou."""
        caminho = self.path.split("?", 1)[0]
        if prefixo and caminho == prefixo:  # sem a barra no fim, os caminhos relativos da página quebrariam
            self.send_response(HTTPStatus.MOVED_PERMANENTLY)
            self.send_header("Location", prefixo + "/")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return None
        if prefixo and caminho.startswith(prefixo + "/"):
            caminho = caminho[len(prefixo):]
        return caminho

    def _corpo(self):
        tamanho = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(tamanho) or b"{}")

    def do_GET(self):
        caminho = self._rota()
        if caminho is None:
            return
        if caminho in ("/", "/index.html"):
            corpo = PAGINA.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(corpo)))
            self.end_headers()
            self.wfile.write(corpo)
        elif caminho == "/api/opcoes":
            self._json({
                "llm": descricao_llm(host_llm, com_endereco=False),
                "modelos": modelos_do_ollama(),
                "tipos": {t: list(v["generos"]) for t, v in TIPOS_TEXTUAIS.items()},
            })
        elif caminho.startswith("/api/tarefa/"):
            with trava:
                tarefa = dict(tarefas.get(caminho.rsplit("/", 1)[-1], {}))
            self._json(tarefa if tarefa else {"erro": "Tarefa não encontrada."},
                       HTTPStatus.OK if tarefa else HTTPStatus.NOT_FOUND)
        elif caminho == "/api/historico":
            self._json(historico())
        elif caminho.startswith("/api/historico/"):
            dados = ler_do_historico(unquote(caminho.rsplit("/", 1)[-1]))
            self._json(dados if dados else {"erro": "Arquivo não encontrado."},
                       HTTPStatus.OK if dados else HTTPStatus.NOT_FOUND)
        else:
            self._json({"erro": "Rota não encontrada."}, HTTPStatus.NOT_FOUND)

    def do_POST(self):
        caminho = self._rota()
        if caminho is None:
            return
        try:
            dados = self._corpo()
        except (ValueError, json.JSONDecodeError):
            return self._json({"erro": "Requisição inválida."}, HTTPStatus.BAD_REQUEST)
        if caminho == "/api/codificar":
            erro = validar_codificacao(dados)
            if erro:
                return self._json({"erro": erro}, HTTPStatus.BAD_REQUEST)
            dados = {c: str(dados[c]) if c == "senha" else str(dados[c]).strip() for c in CAMPOS}
            id_tarefa = uuid.uuid4().hex
            with trava:
                tarefas[id_tarefa] = {"estado": "rodando", "feito": 0, "total": len(dados["mensagem"].split())}
            threading.Thread(target=codificar_em_segundo_plano, args=(id_tarefa, dados), daemon=True).start()
            self._json({"tarefa": id_tarefa})
        elif caminho == "/api/decodificar":
            texto, senha = str(dados.get("texto", "")).strip(), str(dados.get("senha", ""))
            if not texto or not senha:
                return self._json({"erro": "Preencha o texto e a senha."}, HTTPStatus.BAD_REQUEST)
            # Textos antigos do histórico, de outras versões do método, usam outra faixa de posições
            estrategia = str(dados.get("estrategia") or ESTRATEGIA)
            self._json({"mensagem": decodificar(texto, senha, posicao_maxima(estrategia))})
        else:
            self._json({"erro": "Rota não encontrada."}, HTTPStatus.NOT_FOUND)


def perguntar(titulo, opcoes):
    """Pergunta no terminal e devolve a chave da opção escolhida (Enter escolhe a primeira)."""
    print(titulo)
    for i, (_, texto) in enumerate(opcoes, 1):
        print(f"  [{i}] {texto}")
    while True:
        r = input("Escolha (Enter = 1): ").strip() or "1"
        if r.isdigit() and 1 <= int(r) <= len(opcoes):
            return opcoes[int(r) - 1][0]
        print("Opção inválida.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llm", nargs="+", metavar="LLM", help=AJUDA_LLM)
    ap.add_argument("--web", choices=["local", "publico"],
                    help="local: só neste computador (127.0.0.1); publico: aceita acessos de fora (0.0.0.0)")
    ap.add_argument("--porta", type=int, help="padrão: 8765 no modo local e 80 no público")
    ap.add_argument("--prefixo", default="/esteganografia",
                    help="prefixo aceito nos caminhos, para funcionar atrás de um proxy (padrão /esteganografia; "
                         "use \"\" para nenhum)")
    ap.add_argument("--sem-navegador", action="store_true", help="não abre o navegador automaticamente")
    ap.add_argument("--paralelo", type=int, default=1,
                    help="pedidos simultâneos ao Ollama (padrão 1; use 2 só se o modelo couber inteiro na placa de "
                         "vídeo e o Ollama tiver OLLAMA_NUM_PARALLEL >= 2)")
    args = ap.parse_args()
    interativo = sys.stdin.isatty()
    if args.llm:
        host = ler_llm(args.llm)
    elif interativo and perguntar("Onde rodar a LLM?", [
            ("local", "Ollama deste computador"),
            ("servidor", "Um servidor de LLM (pede a URL)")]) == "servidor":
        host = endereco_llm("servidor", perguntar_url_servidor())
    else:
        host = None
    web = args.web or (perguntar("Onde abrir a página?", [
        ("local", "Só neste computador (http://127.0.0.1)"),
        ("publico", "Servidor público (porta 80, acesso de fora)")]) if interativo else "local")

    global paralelo, host_llm, prefixo
    paralelo = max(1, args.paralelo)
    host_llm = host
    prefixo = "/" + args.prefixo.strip("/") if args.prefixo.strip("/") else ""
    publico = web == "publico"
    porta = args.porta or (80 if publico else 8765)
    try:
        servidor = ThreadingHTTPServer(("0.0.0.0" if publico else "127.0.0.1", porta), Rotas)
    except PermissionError:
        sys.exit(f"Sem permissão para abrir a porta {porta}. No Linux, portas abaixo de 1024 pedem root ou a "
                 f"capacidade CAP_NET_BIND_SERVICE (veja implantacao/esteganografia.service), ou use --porta 8080.")
    except OSError as e:
        sys.exit(f"Não foi possível abrir a porta {porta}: {e}")

    modelos = modelos_do_ollama()
    print(f"LLM: {descricao_llm(host_llm)} ({len(modelos)} modelos disponíveis)")
    if publico:
        print(f"Página pública na porta {porta}, aceitando acessos de fora"
              + (f" (em / e em {prefixo}/)." if prefixo else "."))
        print(f"Neste computador: http://127.0.0.1:{porta}/")
    else:
        endereco = f"http://127.0.0.1:{porta}"
        print(f"Página em {endereco}")
        if not args.sem_navegador:
            webbrowser.open(endereco)
    print(f"Os resultados ficam em {os.path.abspath(PASTA_SAIDAS)}. Ctrl+C para encerrar.", flush=True)
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        print("\nEncerrando.")
        servidor.server_close()


if __name__ == "__main__":
    main()
