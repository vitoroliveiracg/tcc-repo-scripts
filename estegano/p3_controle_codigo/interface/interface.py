import customtkinter as ctk
from tkinter import messagebox
import threading
import json
import os
import glob
import sys
import uuid
from pathlib import Path

from ollama import Client

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # raiz do repositório (pacote estegano)
from estegano import TIPOS_TEXTUAIS, EsteganografiaComSenha, decodificar

ESTRATEGIA = "P3"
MAX_TENTATIVAS = 5      # Mesmos parâmetros do benchmark
TIMEOUT_SEGUNDOS = 60
PASTA_SAIDAS = "saidas_txt"

# Configurações do CustomTkinter
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Esteganografia com LLM local (P3)")
        self.geometry("900x700")
        self.minsize(820, 600)

        self.ollama_client = Client()

        self.lbl_titulo = ctk.CTkLabel(self, text="Esteganografia por LLM", font=ctk.CTkFont(size=24, weight="bold"))
        self.lbl_titulo.pack(pady=(20, 0))
        self.lbl_subtitulo = ctk.CTkLabel(self, text="Modelo P3: a senha define a posição de cada palavra")
        self.lbl_subtitulo.pack(pady=(0, 0))

        # Criação das abas
        self.tabview = ctk.CTkTabview(self, width=860, height=580)
        self.tabview.pack(padx=20, pady=(10, 15), fill="both", expand=True)

        self.tabview.add("Codificar")
        self.tabview.add("Histórico")
        self.tabview.add("Decodificar")

        self.setup_encode_tab()
        self.setup_history_tab()
        self.setup_decode_tab()

    # ====
    # Aba Codificar
    # ====
    def setup_encode_tab(self):
        tab = self.tabview.tab("Codificar")

        modelos_disponiveis = self.get_ollama_models()

        self.lbl_modelo = ctk.CTkLabel(tab, text="Modelo Ollama:", font=ctk.CTkFont(weight="bold"))
        self.lbl_modelo.grid(row=0, column=0, padx=20, pady=(15, 5), sticky="w")
        self.combo_modelo = ctk.CTkComboBox(tab, values=modelos_disponiveis, width=300)
        self.combo_modelo.grid(row=1, column=0, padx=20, pady=0, sticky="w")
        self.combo_modelo.set(modelos_disponiveis[0] if modelos_disponiveis else "")

        self.lbl_tema = ctk.CTkLabel(tab, text="Tema do Texto (Ex: Reciclagem):", font=ctk.CTkFont(weight="bold"))
        self.lbl_tema.grid(row=0, column=1, padx=20, pady=(15, 5), sticky="w")
        self.entry_tema = ctk.CTkEntry(tab, width=300, placeholder_text="Digite o tema do texto")
        self.entry_tema.grid(row=1, column=1, padx=20, pady=0, sticky="w")

        # Tipo e gênero textual (o combo de gêneros depende do tipo escolhido)
        tipos = list(TIPOS_TEXTUAIS)

        self.lbl_tipo = ctk.CTkLabel(tab, text="Tipo Textual:", font=ctk.CTkFont(weight="bold"))
        self.lbl_tipo.grid(row=2, column=0, padx=20, pady=(20, 5), sticky="w")
        self.combo_tipo = ctk.CTkComboBox(tab, values=tipos, width=300, state="readonly", command=self.on_tipo_change)
        self.combo_tipo.grid(row=3, column=0, padx=20, pady=0, sticky="w")

        self.lbl_genero = ctk.CTkLabel(tab, text="Gênero Textual:", font=ctk.CTkFont(weight="bold"))
        self.lbl_genero.grid(row=2, column=1, padx=20, pady=(20, 5), sticky="w")
        self.combo_genero = ctk.CTkComboBox(tab, values=[], width=300, state="readonly")
        self.combo_genero.grid(row=3, column=1, padx=20, pady=0, sticky="w")

        self.combo_tipo.set(tipos[0])
        self.on_tipo_change(tipos[0])

        self.lbl_mensagem = ctk.CTkLabel(tab, text="Mensagem Secreta para Esconder:", font=ctk.CTkFont(weight="bold"))
        self.lbl_mensagem.grid(row=4, column=0, padx=20, pady=(20, 5), sticky="w")
        self.entry_mensagem = ctk.CTkEntry(tab, width=300, placeholder_text="Digite a palavra ou frase secreta")
        self.entry_mensagem.grid(row=5, column=0, padx=20, pady=0, sticky="w")

        # Senha: define a posição de cada palavra; a mesma senha é usada para decodificar
        self.lbl_senha = ctk.CTkLabel(tab, text="Senha:", font=ctk.CTkFont(weight="bold"))
        self.lbl_senha.grid(row=4, column=1, padx=20, pady=(20, 5), sticky="w")
        self.entry_senha = ctk.CTkEntry(tab, width=300, show="*", placeholder_text="Senha combinada com o destinatário")
        self.entry_senha.grid(row=5, column=1, padx=20, pady=0, sticky="w")
        self.var_mostrar_senha = ctk.BooleanVar(value=False)
        self.chk_mostrar_senha = ctk.CTkCheckBox(tab, text="Mostrar senha", variable=self.var_mostrar_senha,
                                                 command=lambda: self.entry_senha.configure(
                                                     show="" if self.var_mostrar_senha.get() else "*"))
        self.chk_mostrar_senha.grid(row=6, column=1, padx=20, pady=(5, 0), sticky="w")

        # Botões centralizados
        self.frame_botoes = ctk.CTkFrame(tab, fg_color="transparent")
        self.frame_botoes.grid(row=7, column=0, columnspan=2, pady=(12, 4))

        self.btn_codificar = ctk.CTkButton(self.frame_botoes, text="Iniciar Codificação", height=40,
                                           font=ctk.CTkFont(weight="bold"), command=self.start_encoding)
        self.btn_codificar.pack(side="left", padx=10)

        self.btn_limpar_cod = ctk.CTkButton(self.frame_botoes, text="Limpar Campos", height=40, fg_color="gray",
                                            hover_color="#555555", command=self.clear_encode_fields)
        self.btn_limpar_cod.pack(side="left", padx=10)

        self.lbl_status = ctk.CTkLabel(tab, text="")
        self.lbl_status.grid(row=8, column=0, columnspan=2, padx=20, pady=0)
        if not modelos_disponiveis:
            self.lbl_status.configure(text="Nenhum modelo encontrado no Ollama. Baixe um, por exemplo: ollama pull gemma3:4b",
                                      text_color="orange")

        # Resultado
        self.lbl_resultado = ctk.CTkLabel(tab, text="Texto Gerado (com a mensagem oculta):", font=ctk.CTkFont(weight="bold"))
        self.lbl_resultado.grid(row=9, column=0, columnspan=2, padx=20, pady=(4, 5), sticky="w")
        self.text_gerado = ctk.CTkTextbox(tab, width=800, height=160)
        self.text_gerado.grid(row=10, column=0, columnspan=2, padx=20, pady=0)

    def on_tipo_change(self, tipo):
        generos = list(TIPOS_TEXTUAIS[tipo]["generos"])
        self.combo_genero.configure(values=generos)
        self.combo_genero.set(generos[0])

    def clear_encode_fields(self):
        self.entry_tema.delete(0, "end")
        self.entry_mensagem.delete(0, "end")
        self.entry_senha.delete(0, "end")
        primeiro_tipo = list(TIPOS_TEXTUAIS)[0]
        self.combo_tipo.set(primeiro_tipo)
        self.on_tipo_change(primeiro_tipo)
        self.text_gerado.delete("0.0", "end")
        self.lbl_status.configure(text="")

    def get_ollama_models(self):
        try:
            models_info = self.ollama_client.list()
            # Pega o 'name' ou 'model' dependendo da versão do Ollama
            return [m.get('model', m.get('name', '')) for m in models_info.get('models', [])]
        except Exception as e:
            print(f"Erro ao listar modelos (o Ollama está aberto?): {e}")
            return []

    def think_do_modelo(self, modelo):
        """Como no benchmark: modelos com raciocínio rodam com ele desligado (muito mais rápido, mesmo resultado)."""
        try:
            capacidades = list(self.ollama_client.show(modelo).capabilities or [])
            return False if "thinking" in capacidades else None
        except Exception:
            return None

    def start_encoding(self):
        modelo = self.combo_modelo.get()
        tema = self.entry_tema.get().strip()
        mensagem = self.entry_mensagem.get().strip()
        senha = self.entry_senha.get()
        tipo = self.combo_tipo.get()
        genero = self.combo_genero.get()

        if not modelo or not tema or not mensagem or not senha or not tipo or not genero:
            messagebox.showwarning("Aviso", "Preencha todos os campos, inclusive a senha!")
            return

        self.btn_codificar.configure(state="disabled")
        self.btn_limpar_cod.configure(state="disabled")
        self.lbl_status.configure(text="Codificando... (O Ollama está gerando o texto. Aguarde.)", text_color="yellow")

        # Roda em outra thread para a janela não travar
        threading.Thread(target=self.run_encoding, args=(modelo, mensagem, senha, tema, tipo, genero), daemon=True).start()

    def run_encoding(self, modelo, mensagem, senha, tema, tipo, genero):
        """Roda fora da thread da interface: toda atualização de widget passa por self.after."""
        try:
            estegano = EsteganografiaComSenha(modelo, ESTRATEGIA, max_tentativas=MAX_TENTATIVAS,
                                             timeout_seconds=TIMEOUT_SEGUNDOS, think=self.think_do_modelo(modelo))
            texto_final = estegano.codificar(mensagem, senha, tema, tipo, genero)
            na_posicao = sum(e["sucesso"] for e in estegano.estatisticas)
            total = len(estegano.estatisticas)

            os.makedirs(PASTA_SAIDAS, exist_ok=True)
            arquivo_saida = os.path.join(PASTA_SAIDAS, f"saida_p3_{modelo.replace(':', '_')}_{uuid.uuid4().hex[:6]}.json")
            dados_saida = {
                "modelo": modelo,
                "estrategia": ESTRATEGIA,
                "mensagem_original": mensagem,
                "senha": senha,
                "tema": tema,
                "tipo_textual": tipo,
                "genero_textual": genero,
                "texto_gerado": texto_final,
                "palavras_na_posicao": f"{na_posicao}/{total}",
            }
            with open(arquivo_saida, "w", encoding="utf-8") as f:
                json.dump(dados_saida, f, indent=4, ensure_ascii=False)

            self.after(0, self.encoding_ok, texto_final, arquivo_saida, na_posicao, total)
        except Exception as e:
            self.after(0, self.encoding_erro, str(e))

    def encoding_ok(self, texto_final, arquivo_saida, na_posicao, total):
        self.text_gerado.delete("0.0", "end")
        self.text_gerado.insert("0.0", texto_final)
        cor = "green" if na_posicao == total else "orange"
        self.lbl_status.configure(text=f"{na_posicao} de {total} palavras na posição. Resultado salvo em: {arquivo_saida}",
                                  text_color=cor)
        self.refresh_history()
        self.liberar_botoes()

    def encoding_erro(self, erro):
        self.lbl_status.configure(text="Erro na geração", text_color="red")
        messagebox.showerror("Erro na codificação", erro)
        self.liberar_botoes()

    def liberar_botoes(self):
        self.btn_codificar.configure(state="normal")
        self.btn_limpar_cod.configure(state="normal")

    # ====
    # Aba Histórico
    # ====
    def setup_history_tab(self):
        tab = self.tabview.tab("Histórico")

        self.frame_lista = ctk.CTkScrollableFrame(tab, width=250, height=500)
        self.frame_lista.pack(side="left", fill="y", padx=10, pady=10)

        self.frame_detalhes = ctk.CTkFrame(tab, width=550, height=500)
        self.frame_detalhes.pack(side="right", fill="both", expand=True, padx=10, pady=10)

        self.lbl_hist_detalhes = ctk.CTkLabel(self.frame_detalhes, text="Selecione um item no histórico",
                                              font=ctk.CTkFont(size=16, weight="bold"))
        self.lbl_hist_detalhes.pack(pady=(15, 10))

        self.lbl_hist_tema = ctk.CTkLabel(self.frame_detalhes, text="Tema:", font=ctk.CTkFont(weight="bold"))
        self.lbl_hist_tema.pack(anchor="w", padx=15, pady=(0, 0))
        self.hist_tema = ctk.CTkTextbox(self.frame_detalhes, width=500, height=40)
        self.hist_tema.pack(padx=15, pady=5)

        self.lbl_hist_texto = ctk.CTkLabel(self.frame_detalhes, text="Texto Gerado:", font=ctk.CTkFont(weight="bold"))
        self.lbl_hist_texto.pack(anchor="w", padx=15, pady=(10, 0))
        self.hist_texto = ctk.CTkTextbox(self.frame_detalhes, width=500, height=230)
        self.hist_texto.pack(padx=15, pady=5)

        self.lbl_hist_senha = ctk.CTkLabel(self.frame_detalhes, text="Senha:", font=ctk.CTkFont(weight="bold"))
        self.lbl_hist_senha.pack(anchor="w", padx=15, pady=(10, 0))
        self.hist_senha = ctk.CTkTextbox(self.frame_detalhes, width=500, height=40)
        self.hist_senha.pack(padx=15, pady=5)

        self.btn_levar_decodificar = ctk.CTkButton(self.frame_detalhes, text="Levar para Decodificar",
                                                   command=self.levar_para_decodificar)
        self.btn_levar_decodificar.pack(pady=(5, 10))

        self.btn_refresh = ctk.CTkButton(self.frame_lista, text="Atualizar Lista", command=self.refresh_history)
        self.btn_refresh.pack(pady=(0, 10))

        self.refresh_history()

    def refresh_history(self):
        # Limpa os botões antigos da lista, exceto o de atualizar
        for widget in self.frame_lista.winfo_children():
            if isinstance(widget, ctk.CTkButton) and widget.cget("text") != "Atualizar Lista":
                widget.destroy()

        os.makedirs(PASTA_SAIDAS, exist_ok=True)
        arquivos = glob.glob(os.path.join(PASTA_SAIDAS, "*.json"))
        arquivos.sort(key=os.path.getmtime, reverse=True)  # Mais recentes primeiro

        for arq in arquivos:
            nome = os.path.basename(arq)
            btn = ctk.CTkButton(self.frame_lista, text=nome, fg_color="transparent", border_width=1,
                                command=lambda a=arq: self.load_history_file(a))
            btn.pack(pady=5, padx=5, fill="x")

    def load_history_file(self, filepath):
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                dados = json.load(f)

            self.lbl_hist_detalhes.configure(
                text=f"Modelo: {dados.get('modelo')} | Mensagem Oculta: {dados.get('mensagem_original')}\n"
                     f"Tipo: {dados.get('tipo_textual', '-')} | Gênero: {dados.get('genero_textual', '-')}"
                     f" | Na posição: {dados.get('palavras_na_posicao', '-')}"
            )

            self.hist_tema.delete("0.0", "end")
            self.hist_tema.insert("0.0", dados.get("tema", ""))

            self.hist_texto.delete("0.0", "end")
            self.hist_texto.insert("0.0", dados.get("texto_gerado", ""))

            self.hist_senha.delete("0.0", "end")
            self.hist_senha.insert("0.0", dados.get("senha", "—"))

        except Exception as e:
            messagebox.showerror("Erro", f"Não foi possível ler o arquivo: {e}")

    def levar_para_decodificar(self):
        texto = self.hist_texto.get("0.0", "end").strip()
        senha = self.hist_senha.get("0.0", "end").strip()
        if not texto:
            messagebox.showwarning("Aviso", "Selecione um item do histórico primeiro.")
            return
        self.clear_decode_fields()
        self.dec_texto.insert("0.0", texto)
        if senha and senha != "—":
            self.entry_dec_senha.insert(0, senha)
        self.tabview.set("Decodificar")

    # ====
    # Aba Decodificar
    # ====
    def setup_decode_tab(self):
        tab = self.tabview.tab("Decodificar")

        self.lbl_dec_texto = ctk.CTkLabel(tab, text="Texto Gerado (Cole aqui):", font=ctk.CTkFont(weight="bold"))
        self.lbl_dec_texto.pack(pady=(20, 5), anchor="w", padx=30)
        self.dec_texto = ctk.CTkTextbox(tab, width=780, height=260)
        self.dec_texto.pack(pady=0, padx=30)

        self.lbl_dec_senha = ctk.CTkLabel(tab, text="Senha:", font=ctk.CTkFont(weight="bold"))
        self.lbl_dec_senha.pack(pady=(20, 5), anchor="w", padx=30)
        self.entry_dec_senha = ctk.CTkEntry(tab, width=400, show="*", placeholder_text="A mesma senha usada na codificação")
        self.entry_dec_senha.pack(pady=0, padx=30, anchor="w")
        self.var_mostrar_dec = ctk.BooleanVar(value=False)
        self.chk_mostrar_dec = ctk.CTkCheckBox(tab, text="Mostrar senha", variable=self.var_mostrar_dec,
                                               command=lambda: self.entry_dec_senha.configure(
                                                   show="" if self.var_mostrar_dec.get() else "*"))
        self.chk_mostrar_dec.pack(pady=(5, 0), padx=30, anchor="w")

        self.frame_botoes_dec = ctk.CTkFrame(tab, fg_color="transparent")
        self.frame_botoes_dec.pack(pady=20)

        self.btn_decodificar = ctk.CTkButton(self.frame_botoes_dec, text="Decodificar Mensagem", height=40,
                                             font=ctk.CTkFont(weight="bold"), command=self.start_decoding)
        self.btn_decodificar.pack(side="left", padx=10)

        self.btn_limpar_dec = ctk.CTkButton(self.frame_botoes_dec, text="Limpar Campos", height=40, fg_color="gray",
                                            hover_color="#555555", command=self.clear_decode_fields)
        self.btn_limpar_dec.pack(side="left", padx=10)

        self.lbl_dec_resultado = ctk.CTkLabel(tab, text="", font=ctk.CTkFont(size=20, weight="bold"), text_color="#00FF00")
        self.lbl_dec_resultado.pack(pady=10)

    def clear_decode_fields(self):
        self.dec_texto.delete("0.0", "end")
        self.entry_dec_senha.delete(0, "end")
        self.lbl_dec_resultado.configure(text="")

    def start_decoding(self):
        texto = self.dec_texto.get("0.0", "end").strip()
        senha = self.entry_dec_senha.get()

        if not texto or not senha:
            messagebox.showwarning("Aviso", "Preencha o Texto Gerado e a Senha!")
            return

        try:
            # A decodificação não usa o LLM: só refaz as posições a partir da senha
            msg = decodificar(texto, senha)
            self.lbl_dec_resultado.configure(text=f"A mensagem secreta é: {msg}")
        except Exception as e:
            messagebox.showerror("Erro", f"Erro ao decodificar: {e}")


if __name__ == "__main__":
    app = App()
    app.mainloop()
